from torch import nn

from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

from model.contact_timing import TemporalValidHead

class ContextualValidHead(TemporalValidHead):
    def __init__(self,input_dim,hidden_dim=128):
        super().__init__(input_dim,hidden_dim)
        self.context_input=nn.Sequential(nn.LayerNorm(input_dim),nn.Linear(input_dim,32),nn.GELU())
        self.context_memory=nn.GRU(128,64,num_layers=2,batch_first=True,bidirectional=True)
        self.context_output=nn.Linear(128,4)
        nn.init.zeros_(self.context_output.weight);nn.init.zeros_(self.context_output.bias)
    def forward(self,features,mask):
        local=super().forward(features,mask)
        b,t,h,d=features.shape
        if h!=4:raise ValueError('Four-hand joint release head is double-only')
        x=self.context_input(features).flatten(2).masked_fill(~mask[...,None],0)
        packed=pack_padded_sequence(x,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        output,_=self.context_memory(packed)
        output,_=pad_packed_sequence(output,batch_first=True,total_length=t)
        residual=self.context_output(output).masked_fill(~mask[...,None],0)
        return local+residual[:,:,None]
