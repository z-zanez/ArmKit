"""Planned split-complex Fourier transforms composed from ordinary tensor IR."""
from dataclasses import dataclass
from functools import lru_cache
import math

from .constants import constant_table
from .control_flow import for_loop
from .ir import Tensor, arange, as_tensor, select, with_shape_checks
from .source_memory import is_reference
from .types import MatchDim
from .segmented import primitive as _indexed_value

__all__ = ['fft','ifft','rfft','irfft','fftn','ifftn','rfftn','irfftn','plan_fft','FFTPlan']


@dataclass(frozen=True)
class FFTPlan:
    length: int
    algorithm: str
    work_length: int
    permutation: tuple
    cosine: tuple
    sine: tuple
    chirp_real: tuple = ()
    chirp_imag: tuple = ()
    convolution_real: tuple = ()
    convolution_imag: tuple = ()


def _length(n):
    if type(n) is not int or not 1 <= n <= 1073741824:
        raise ValueError('FFT length must be a positive compile-time integer fitting its INT32 work indices')
    return n


def _radix_tables(n):
    bits = n.bit_length()-1
    permutation = []
    for index in range(n):
        reverse = 0
        for _ in range(bits):
            reverse = (reverse<<1)|(index&1)
            index >>= 1
        permutation.append(reverse)
    return (tuple(permutation),tuple(math.cos(-2*math.pi*k/n) for k in range(n//2)),
            tuple(math.sin(-2*math.pi*k/n) for k in range(n//2)))


def _planned_spectrum(values, permutation, cosine, sine):
    """One-time radix-2 transform of a Bluestein convolution kernel."""
    result = [values[i] for i in permutation]
    size = 2
    while size <= len(result):
        half = size//2
        for base in range(0,len(result),size):
            for offset in range(half):
                k = offset*(len(result)//size)
                a,b = result[base+offset],result[base+offset+half]*complex(cosine[k],sine[k])
                result[base+offset],result[base+offset+half] = a+b,a-b
        size *= 2
    return tuple(v.real for v in result),tuple(v.imag for v in result)


@lru_cache(maxsize=32)
def plan_fft(n):
    """Cache immutable radix-2/Bluestein coefficients; no target code is executed."""
    n = _length(n)
    power_two = n&(n-1) == 0
    work = n if power_two else 1<<(2*n-2).bit_length()
    if work > 1073741824: raise ValueError('FFT convolution work length exceeds the INT32 index contract')
    permutation,cosine,sine = _radix_tables(work)
    if power_two: return FFTPlan(n,'radix-2',work,permutation,cosine,sine)
    # Modular phases avoid the loss of precision in converting a large k*k.
    phase = tuple(math.pi*((k*k)%(2*n))/n for k in range(n))
    cr,ci = tuple(math.cos(v) for v in phase),tuple(-math.sin(v) for v in phase)
    values = [0j]*work
    values[0] = 1
    for k in range(1,n): values[k] = values[work-k] = complex(cr[k],-ci[k])
    br,bi = _planned_spectrum(values,permutation,cosine,sine)
    return FFTPlan(n,'bluestein',work,permutation,cosine,sine,cr,ci,br,bi)


def _pair(real, imag, axis):
    if not isinstance(real,Tensor) or is_reference(real) or not real.dtype.floating or not real.shape:
        raise TypeError('FFT requires a nonscalar real floating tensor value')
    if type(axis) is not int or not -len(real.shape) <= axis < len(real.shape):
        raise ValueError('FFT axis out of range')
    axis %= len(real.shape)
    if imag is None: imag = as_tensor(0,real.dtype).broadcast_to(real.shape)
    if (not isinstance(imag,Tensor) or is_reference(imag) or imag.dtype != real.dtype or
            len(imag.shape) != len(real.shape)):
        raise TypeError('FFT imaginary input must match real rank and dtype')
    shape = []
    for a,b in zip(real.shape,imag.shape):
        if type(a) is int and type(b) is int and a != b: raise ValueError('FFT real and imaginary shapes must match')
        shape.append(a if a == b else MatchDim(a,b))
    order = tuple(i for i in range(len(shape)) if i != axis)+(axis,)
    inverse = tuple(order.index(i) for i in range(len(shape)))
    real = real.reshape(shape).cast(real.dtype.accumulator).transpose(*order)
    imag = imag.reshape(shape).cast(imag.dtype.accumulator).transpose(*order)
    return real,imag,inverse


def _resize(value,n):
    # One shape-generic view path keeps symbolic and concrete specialization
    # identical. Crop before padding so interpreter intermediates stay bounded.
    value = value[..., :n].window(-1,1,padding=(0,n)).squeeze(-1)
    value = value[..., :n]
    return value.reshape(value.shape[:-1]+(n,))


def _radix2(real,imag,plan,inverse=False):
    n = plan.work_length
    if n == 1: return real,imag
    permutation = constant_table(plan.permutation,'i32')
    initial = (_indexed_value('take',real,permutation,-1),_indexed_value('take',imag,permutation,-1))
    return _radix_stages(*initial,plan,inverse=inverse)


def _radix_stages(real,imag,plan,inverse=False,decimation='time'):
    n = plan.work_length
    bits = n.bit_length()-1
    def stage(iteration,r,i):
        coords = arange(n)
        level = bits-1-iteration if decimation=='frequency' else iteration
        half = 1<<level
        offset = coords&(half-1)
        first = coords&(~half)
        second = first+half
        k = offset<<(bits-1-level)
        cosine = constant_table(plan.cosine,real.dtype).gather(k)
        sine = constant_table(plan.sine,real.dtype).gather(k)
        if inverse: sine = -sine
        ar,ai = _indexed_value('take',r,first,-1),_indexed_value('take',i,first,-1)
        br,bi = _indexed_value('take',r,second,-1),_indexed_value('take',i,second,-1)
        low = (coords&half).eq(0)
        if decimation=='frequency':
            difference_real,difference_imag = ar-br,ai-bi
            tr = difference_real*cosine-difference_imag*sine
            ti = difference_real*sine+difference_imag*cosine
            return select(low,ar+br,tr),select(low,ai+bi,ti)
        tr,ti = br*cosine-bi*sine,br*sine+bi*cosine
        return ar+select(low,tr,-tr),ai+select(low,ti,-ti)
    return for_loop(bits,(real,imag),stage)


def _forward(real,imag,n):
    plan = plan_fft(n)
    if plan.algorithm == 'radix-2': return _radix2(real,imag,plan)
    cr,ci = constant_table(plan.chirp_real,real.dtype),constant_table(plan.chirp_imag,real.dtype)
    r,i = real*cr-imag*ci,real*ci+imag*cr
    r,i = _radix_stages(_resize(r,plan.work_length),_resize(i,plan.work_length),plan,decimation='frequency')
    br = constant_table(tuple(plan.convolution_real[index] for index in plan.permutation),real.dtype)
    bi = constant_table(tuple(plan.convolution_imag[index] for index in plan.permutation),real.dtype)
    r,i = _radix_stages(r*br-i*bi,r*bi+i*br,plan,inverse=True)
    r,i = r[...,:n]/plan.work_length,i[...,:n]/plan.work_length
    return r*cr-i*ci,r*ci+i*cr


def _transform(real,imag,n,norm,inverse):
    if norm not in (None,'backward','forward','ortho'): raise ValueError('FFT norm must be backward, forward or ortho')
    n = _length(n)
    real,imag = _resize(real,n),_resize(imag,n)
    r,i = _forward(real,-imag if inverse else imag,n)
    if inverse: i = -i
    scale = 1/math.sqrt(n) if norm == 'ortho' else 1/n if (norm == 'forward') != inverse else 1
    return (r*scale,i*scale) if scale != 1 else (r,i)


def fft(real,imag=None,*,n=None,axis=-1,norm='backward'):
    """Complex forward FFT; return (real, imag) in accumulator precision."""
    r,i,order = _pair(real,imag,axis)
    checked = (r,i)
    r,i = _transform(r,i,r.shape[-1] if n is None else n,norm,False)
    return tuple(with_shape_checks(value.transpose(*order),*checked) for value in (r,i))


def ifft(real,imag=None,*,n=None,axis=-1,norm='backward'):
    """Complex inverse FFT, using the same split-complex storage contract."""
    r,i,order = _pair(real,imag,axis)
    checked = (r,i)
    r,i = _transform(r,i,r.shape[-1] if n is None else n,norm,True)
    return tuple(with_shape_checks(value.transpose(*order),*checked) for value in (r,i))


def rfft(value,*,n=None,axis=-1,norm='backward'):
    """Real-input FFT returning the nonnegative-frequency split-complex pair."""
    r,i,order = _pair(value,None,axis)
    n = _length(r.shape[-1] if n is None else n)
    r,i = _transform(r,i,n,norm,False)
    return r[...,:n//2+1].transpose(*order),i[...,:n//2+1].transpose(*order)


def irfft(real,imag=None,*,n=None,axis=-1,norm='backward'):
    """Hermitian half-spectrum to real output; pass n for odd-length results."""
    r,i,order = _pair(real,imag,axis)
    checked = (r,i)
    if n is None:
        if type(r.shape[-1]) is not int: raise ValueError('symbolic half spectra require an explicit FFT length')
        n = 2*(r.shape[-1]-1)
    n = _length(n)
    r,i = _resize(r,n//2+1),_resize(i,n//2+1)
    coords = arange(n)
    indices = select(coords <= n//2,coords,n-coords)
    r,i = _indexed_value('take',r,indices,-1),_indexed_value('take',i,indices,-1)
    endpoint = coords.eq(0)
    if n%2 == 0: endpoint = endpoint|coords.eq(n//2)
    i = select(endpoint,0,select(coords <= n//2,i,-i))
    r,_ = _transform(r,i,n,norm,True)
    return with_shape_checks(r.transpose(*order),*checked)


def _axes(real,s,axes):
    if not isinstance(real,Tensor) or not real.shape: raise TypeError('FFT requires a nonscalar tensor')
    if s is not None and (not isinstance(s,(tuple,list)) or not s):
        raise ValueError('FFT shape must be a nonempty tuple/list')
    if axes is None: axes = tuple(range(len(real.shape)-(len(s) if s is not None else len(real.shape)),len(real.shape)))
    if not isinstance(axes,(tuple,list)) or not axes: raise ValueError('FFT axes must be nonempty')
    if any(type(a) is not int or not -len(real.shape) <= a < len(real.shape) for a in axes):
        raise ValueError('FFT axis out of range')
    axes = tuple(a%len(real.shape) for a in axes)
    if len(set(axes)) != len(axes): raise ValueError('FFT axes must be distinct')
    if s is not None and len(s) != len(axes): raise ValueError('FFT shape and axes lengths must match')
    return tuple(s) if s is not None else (None,)*len(axes),axes


def fftn(real,imag=None,*,s=None,axes=None,norm='backward'):
    sizes,axes = _axes(real,s,axes)
    for n,axis in zip(sizes,axes): real,imag = fft(real,imag,n=n,axis=axis,norm=norm)
    return real,imag


def ifftn(real,imag=None,*,s=None,axes=None,norm='backward'):
    sizes,axes = _axes(real,s,axes)
    for n,axis in zip(sizes,axes): real,imag = ifft(real,imag,n=n,axis=axis,norm=norm)
    return real,imag


def rfftn(value,*,s=None,axes=None,norm='backward'):
    sizes,axes = _axes(value,s,axes)
    real,imag = rfft(value,n=sizes[-1],axis=axes[-1],norm=norm)
    for n,axis in zip(sizes[:-1],axes[:-1]): real,imag = fft(real,imag,n=n,axis=axis,norm=norm)
    return real,imag


def irfftn(real,imag=None,*,s=None,axes=None,norm='backward'):
    sizes,axes = _axes(real,s,axes)
    for n,axis in zip(sizes[:-1],axes[:-1]): real,imag = ifft(real,imag,n=n,axis=axis,norm=norm)
    return irfft(real,imag,n=sizes[-1],axis=axes[-1],norm=norm)
