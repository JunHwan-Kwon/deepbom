"""Bounded NumPy statistics over every stored value; never executes a model."""
import hashlib, math
import numpy as np

BITS = {'BOOL':8,'U8':8,'I8':8,'U16':16,'I16':16,'U32':32,'I32':32,'U64':64,'I64':64,
        'F16':16,'BF16':16,'F32':32,'F64':64,'C64':64,'F4':4,'F6_E2M3':6,'F6_E3M2':6,
        'F8_E4M3':8,'F8_E5M2':8,'F8_E4M3FNUZ':8,'F8_E5M2FNUZ':8,'F8_E8M0':8}
NP_TYPES = {'BOOL':'u1','U8':'u1','I8':'i1','U16':'<u2','I16':'<i2','U32':'<u4','I32':'<i4',
            'U64':'<u8','I64':'<i8','F16':'<f2','F32':'<f4','F64':'<f8','C64':'<c8'}

def fp8_table(dtype):
    out=[]
    for b in range(256):
        if dtype=='F8_E8M0': value=float('nan') if b==255 else 2.0**(b-127)
        else:
            e4='E4M3' in dtype; mantbits=3 if e4 else 2; bias=(8 if e4 else 16) if dtype.endswith('FNUZ') else (7 if e4 else 15)
            exponent=(b&127)>>mantbits; mantissa=b&((1<<mantbits)-1)
            if dtype.endswith('FNUZ') and b==128: value=float('nan')
            elif dtype=='F8_E4M3' and (b&127)==127: value=float('nan')
            elif dtype=='F8_E5M2' and exponent==31: value=float('nan') if mantissa else float('inf')
            else: value=math.ldexp(mantissa/(1<<mantbits),1-bias) if exponent==0 else math.ldexp(1+mantissa/(1<<mantbits),exponent-bias)
            if b&128: value=-value
        out.append(value)
    return np.array(out,dtype=np.float64)
FP8={name:fp8_table(name) for name in BITS if name.startswith('F8_')}
FP4=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6])

def decode(raw,dtype):
    if dtype in NP_TYPES: return np.frombuffer(raw,dtype=NP_TYPES[dtype])
    if dtype=='BF16': return (np.frombuffer(raw,dtype='<u2').astype(np.uint32)<<16).view(np.float32)
    if dtype in FP8: return FP8[dtype][np.frombuffer(raw,dtype=np.uint8)]
    if dtype=='F4':
        bits=np.frombuffer(raw,dtype=np.uint8); out=np.empty(len(bits)*2,dtype=np.float64)
        out[0::2]=FP4[bits&15];out[1::2]=FP4[bits>>4];return out
    return None

def bit_nonfinite(raw,dtype):
    formats={'F16':('<u2',0x7c00),'BF16':('<u2',0x7f80),'F32':('<u4',0x7f800000),'F64':('<u8',0x7ff0000000000000)}
    if dtype in formats:
        fmt,mask=formats[dtype];a=np.frombuffer(raw,dtype=fmt);return int(np.count_nonzero((a&mask)==mask))
    if dtype.startswith('F8_'):
        a=np.frombuffer(raw,dtype=np.uint8)
        if dtype=='F8_E4M3': return int(np.count_nonzero((a&127)==127))
        if dtype=='F8_E5M2': return int(np.count_nonzero((a&124)==124))
        return int(np.count_nonzero(a==(255 if dtype=='F8_E8M0' else 128)))
    return None if dtype=='C64' or dtype not in BITS else 0

class Statistics:
    def __init__(self):
        self.count=self.finite=self.nan=self.posinf=self.neginf=self.zero=self.negative_zero=self.negative=0
        self.minimum=self.maximum=None;self.mean=np.longdouble(0);self.scale=0.;self.squares=np.longdouble(0)
        self.integer=True;self.invalid_encoding=0
    def add(self,values,dtype=None):
        if np.iscomplexobj(values):
            # Separate component statistics must not silently turn complex weights into real values.
            raise ValueError('Complex values require component statistics')
        self.count+=values.size;mask=np.isfinite(values);v=values[mask];n=v.size
        self.nan+=int(np.count_nonzero(np.isnan(values)));self.posinf+=int(np.count_nonzero(np.isposinf(values)));self.neginf+=int(np.count_nonzero(np.isneginf(values)))
        self.zero+=int(np.count_nonzero(v==0));self.negative+=int(np.count_nonzero(v<0))
        self.negative_zero+=int(np.count_nonzero((v==0)&np.signbit(v)))
        integer=np.issubdtype(values.dtype,np.integer);self.integer &= integer
        if dtype=='BOOL': self.invalid_encoding+=int(np.count_nonzero((values!=0)&(values!=1)))
        if not n:return
        lo=v.min().item();hi=v.max().item();self.minimum=lo if self.minimum is None else min(self.minimum,lo);self.maximum=hi if self.maximum is None else max(self.maximum,hi)
        # Float64 vector reductions; long-double accumulation prevents overflow of the reduction totals.
        vf=v.astype(np.float64,copy=False);block_scale=max(abs(float(lo)),abs(float(hi)))
        block_mean=np.longdouble(np.mean(vf/block_scale,dtype=np.float64))*np.longdouble(block_scale) if block_scale else np.longdouble(0)
        total=self.finite+n;self.mean=self.mean*(np.longdouble(self.finite)/total)+block_mean*(np.longdouble(n)/total)
        if block_scale:
            block_squares=np.longdouble(np.sum((vf/block_scale)**2,dtype=np.float64))
            scale=max(self.scale,block_scale)
            self.squares=self.squares*(np.longdouble(self.scale)/scale)**2+block_squares*(np.longdouble(block_scale)/scale)**2;self.scale=scale
        self.finite=total
    def result(self):
        def number(value):
            f=float(value);return f if math.isfinite(f) else None
        return {'value_count':self.count,'finite_value_count':self.finite,'nan_value_count':self.nan,
                'positive_infinity_value_count':self.posinf,'negative_infinity_value_count':self.neginf,
                'nonfinite_value_count':self.nan+self.posinf+self.neginf,'zero_value_count':self.zero,
                'negative_zero_value_count':self.negative_zero,'negative_value_count':self.negative,
                'minimum_finite':str(self.minimum) if self.integer and self.minimum is not None else self.minimum,
                'maximum_finite':str(self.maximum) if self.integer and self.maximum is not None else self.maximum,
                'integer_extrema_encoding':'exact_decimal_string' if self.integer else None,
                'arithmetic_mean_finite':number(self.mean) if self.finite else None,
                'l2_norm_finite':number(np.longdouble(self.scale)*np.sqrt(self.squares)) if self.finite else None,
                'rms_finite':number(np.longdouble(self.scale)*np.sqrt(self.squares/self.finite)) if self.finite else None,
                'invalid_encoding_value_count':self.invalid_encoding,
                'all_zero':self.count>0 and self.zero==self.count,
                'constant_finite':self.count>0 and self.finite==self.count and self.minimum==self.maximum,
                'statistics_method':'All values; exact counts and extrema; scaled float64 vector reductions with long-double accumulation for moments. No sampling.'}
