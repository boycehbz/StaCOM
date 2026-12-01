import numpy as np

from mix.demo.sketch_route import SampledGroundRoute

class CornerRoute(SampledGroundRoute):
    def __init__(self, length, start=None, span=None, angle=None, turn='right', entry=78., heading=None):
        start=.40 if start is None else start
        span=.16 if span is None else span
        angle=88. if angle is None else angle
        if (not np.isfinite([length,start,span,angle,entry]).all() or length<=0 or
                not 0<start<start+span<1 or not 0<angle<180 or turn not in ('left','right')):
            raise ValueError('Corner needs positive distance, 0 < bend-start < bend-start + bend-span < 1, '
                             'and a bend-angle strictly between 0 and 180 degrees')
        # Include both joins and curvature peaks regardless of the requested span.
        u=np.unique(np.r_[np.linspace(0,start,2049),np.linspace(start,start+span,4097),
                          np.linspace(start+span,1.,1025)])
        self.s=u*length
        signed=np.deg2rad(angle)*(1 if turn=='right' else -1)
        # A wide, gentle rotation leads into the main bend. Both contributions
        # have zero curvature and zero curvature derivative at their endpoints.
        a=np.clip(u/start,0,1)
        b=np.clip((u-start)/span,0,1)
        def ramp(x):
            return x**3*(10+x*(-15+6*x))
        h=np.deg2rad(entry)+signed*(.22*ramp(a)+.78*ramp(b))
        self.kappa=abs(signed)*30/length*(.22*(a*(1-a))**2/start+.78*(b*(1-b))**2/span)
        def integrate(h):
            tangent=np.column_stack((np.sin(h),np.cos(h)))
            return np.vstack(([0.,0.],np.cumsum(.5*(tangent[1:]+tangent[:-1])*np.diff(self.s)[:,None],axis=0)))
        self.points=integrate(h)
        chord=np.arctan2(*self.points[-1])
        if heading is not None:
            h+=np.deg2rad(heading)-chord
            self.points=integrate(h)
        self.heading_deg=float(np.rad2deg(np.arctan2(*self.points[-1]))%360)
        self.params=dict(bend_start=start,bend_span=span,bend_angle_deg=angle,
                         entry_heading_deg=float(np.rad2deg(h[0])%360),
                         exit_heading_deg=float(np.rad2deg(h[-1])%360),
                         main_bend_start_m=start*length,straight_exit_m=(1-start-span)*length)
        self.build_clock()
