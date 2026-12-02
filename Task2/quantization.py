import torch


def nbytes(x):
    return x.numel()*x.element_size()


def pack(q,bits):
    m=8//bits
    shifts=torch.arange(m,device=q.device,dtype=torch.int32)*bits
    return (q.reshape(*q.shape[:-1],-1,m).int()<<shifts).sum(-1).to(torch.uint8)


def unpack(p,bits):
    shifts=torch.arange(8//bits,device=p.device,dtype=torch.int32)*bits
    return ((p.int().unsqueeze(-1)>>shifts)&((1<<bits)-1)).flatten(-2)


class Groups:
    def __init__(self,x,bits,group=64):
        self.shape=x.shape
        self.bits=bits
        x=x.float().reshape(*x.shape[:-1],-1,group)
        self.offset=x.amin(-1,keepdim=True).half()
        self.scale=((x.amax(-1,keepdim=True)-self.offset.float())/((1<<bits)-1)).clamp_min(2**-24).half()
        q=((x-self.offset.float())/self.scale.float()).round().clamp(0,(1<<bits)-1).to(torch.uint8)
        self.payload=pack(q,bits)

    @property
    def bytes(self):
        return sum(nbytes(x) for x in (self.payload,self.scale,self.offset))

    def decode(self):
        return (unpack(self.payload,self.bits)*self.scale.float()+self.offset.float()).reshape(self.shape).half()


class QuantizedLayer:
    def __init__(self,k,v,bits,layout):
        self.channel=layout=='channel'
        self.k=Groups(k.transpose(-1,-2).contiguous() if self.channel else k,bits)
        self.v=Groups(v,bits)

    @property
    def bytes(self):
        return self.k.bytes+self.v.bytes

    def decode(self):
        k=self.k.decode()
        return (k.transpose(-1,-2).contiguous() if self.channel else k),self.v.decode()


def uniform_bytes(length,channels,bits,group=64):
    return channels*((length//group)*(group*bits//8+4)+2*(length%group))


def full_bytes(layers):
    return sum(nbytes(k)+nbytes(v) for k,v in layers)
