import numpy as np

from scipy.interpolate import CubicSpline

from scipy.ndimage import gaussian_filter1d, maximum_filter1d

class SampledGroundRoute:
    """Coordinates and turn-aware timing on an arc-length grid."""
    def build_clock(self):
        length=self.s[-1]
        grid=np.linspace(0.,length,4097)
        ds=grid[1]
        radius=min(.018,length/10)
        density=np.sqrt(.45+np.interp(grid,self.s,self.kappa))
        # Start easing before a bend, not at the single point of greatest curvature.
        density=maximum_filter1d(density,1+2*round(radius/ds),mode='nearest')
        density=np.interp(self.s,grid,gaussian_filter1d(density,radius/ds,mode='nearest'))
        self.curvature_peaks=np.flatnonzero((self.kappa[1:-1]>=self.kappa[:-2]) &
                                            (self.kappa[1:-1]>self.kappa[2:]))+1
        clock=np.r_[0.,np.cumsum((density[1:]+density[:-1])*.5*np.diff(self.s))]
        self.clock=clock*(length/clock[-1])

    def xy(self,s):
        return np.column_stack([np.interp(s,self.s,p) for p in self.points.T])

    def retime(self, nominal):
        return np.interp(nominal,self.clock,self.s)

    def lateral_acceleration(self,s,hz):
        endpoints=np.interp(s,self.s,self.kappa)
        curvature=np.maximum(endpoints[:-1],endpoints[1:])
        # Between frame boundaries, interior curvature maxima also constrain speed.
        i=self.curvature_peaks
        bins=np.searchsorted(s,self.s[i],side='right')-1
        valid=(bins>=0)&(bins<len(curvature))
        np.maximum.at(curvature,bins[valid],self.kappa[i[valid]])
        return curvature*(np.diff(s)*hz)**2

class SketchRoute(SampledGroundRoute):
    def __init__(self, points, length):
        px=np.asarray(points,dtype=float)
        if px.ndim!=2 or px.shape[1]!=2 or len(px)<3 or not np.isfinite(px).all() or length<=0:
            raise ValueError('A sketch needs at least three finite ordered pixel pairs and a positive route length')
        xy=(px-px[0])*[1.,-1.]
        chord=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        if np.any(chord<=0) or np.linalg.norm(xy[-1])<1e-8:
            raise ValueError('Duplicate consecutive points or coincident endpoints in sketch')
        knots=np.r_[0.,np.cumsum(chord)]
        spline=CubicSpline(knots,xy,bc_type='natural')
        u=np.unique(np.r_[knots,np.linspace(0,knots[-1],8193)])
        dense=spline(u)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(dense,axis=0),axis=1))]
        self.scale=length/arc[-1]
        self.s=arc*self.scale
        self.points=dense*self.scale
        self.landmarks=xy*self.scale
        v,a=spline(u,1),spline(u,2)
        speed=np.linalg.norm(v,axis=1)
        if speed.min()<1e-4:
            raise ValueError('Sketch reverses direction too abruptly')
        self.kappa=abs(v[:,0]*a[:,1]-v[:,1]*a[:,0])/(speed**3*self.scale)
        self.build_clock()
        angles=np.unwrap(np.arctan2(v[:,0],v[:,1]))
        self.heading_deg=float(np.degrees(np.arctan2(*xy[-1]))%360)
        self.end_headings_deg=np.degrees(angles[[0,-1]]).tolist()
