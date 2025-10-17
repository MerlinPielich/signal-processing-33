# %% [markdown]
"""
# Assignments Week VI.<br><br>Discrete-time Fourier Transform and Discrete Fourier Transform
<hr style="height:1px; border:none; background-color:blue;">

### Useful Information

**In this notebook you will be working on the mandatory assignments for week six of Signal Processing**. In order to complete the notebook you must complete all of the necessary code blocks (labelled with "Write your code here"), and fill in all answer blocks. Each section of the notebook will state the completion criteria, which summarize everything you need to do to complete that section. **If you are stuck on a section in this notebook, it may be beneficial to check the non-mandatory exercises for this week, since they may have content that can help you!**

Mandatory assignments are pass or fail. **If your notebook is incomplete - meaning you did not complete the task required or answer the necessary questions - then you will automatically fail.** So once you finish this notebook, please look through it to make sure you've answered everything!

<hr style="height:1px; border:none; background-color:blue;">

### Objectives

- Understand and interpret DFT results and spectra computed by using DFTs.
- Create signals in the DFT domain.
- Convert between digital radian frequency to actual frequency in Hz.

<hr style="height:3px; border:none; background-color:blue;">
"""

# %% [markdown]
"""
<h3 style="color:blue;"> <u>Imports for Exercises and Assignments </u></h3> 

Run the code below to import modules that will be used throughout the rest of this notebook.

<br>
"""

# %%
##########################################################################################
# Import various modules into PYTHON. These will be used throughput this Jupyter Notebook
##########################################################################################
# import matplotlib for data visualisation
import matplotlib.pyplot as plt

# import NumPy for better matrix support
import numpy as np

# import Pickle for data serialisation
import pickle as pkl

# import wav for reading files
from scipy.io import wavfile as wv

# import audio for playing audio
from IPython.display import Audio, display

# add path for importing modules to './data'. 
import sys
sys.path.insert(0, './data')

#######################################################################################
#
# function for easy plotting of signals with centered axis and larger figure
#
#   nicesignalplot(scale,values,caption)
#      scale:   array with vertical scale values 't' (float)
#      values:  array with signal values 'x(t)' to plot (float or complex, 
#               in latter case .real will be used)
#      caption: caption of the plot (string)
#
######################################################################################
def nicesignalplot(scale,values,caption):
    myfigure  =  plt.figure(figsize=(15,7.5))
    ax        = myfigure.add_subplot(1, 1, 1)
# Move left y-axis and bottim x-axis to centre, passing through (0,0)
    ax.spines['left'].set_position('zero')
    ax.spines['bottom'].set_position('zero')
# Eliminate upper and right axes
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
# Show ticks in the left and lower axes only
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')

    plt.plot( scale, values)
    plt.title('(nicesignalplot): '+caption)
    plt.show()

###########################################################################################
#
# function for easy plotting of DFT magnitude spectrum with centered axis and larger figure
#
#      nicemagspecplot(N,dftvalues,caption,hvsize)
#      N:          number of samples in x[n] and X[k], is equal to the applied DFT length
#      dftvalues:  array with complex-valued DFT coefficient X[k].
#      caption: caption of the plot (string)
#      hvsize = [hsize,vsize]: array with horizontal width and vertical height of plot. 
#                              Try hvsize = [7,4]
#
##########################################################################################
def nicemagspecplot(N,dftvalues,caption,hvsize,ylabel=r'$|X(\hat{\omega})|$'):
    myfigure  = plt.figure(figsize=hvsize)
    ax        = myfigure.add_subplot(1, 1, 1)
# Move left y-axis and bottim x-axis to centre, passing through (0,0)
    ax.spines['left'].set_position('zero')
    ax.spines['bottom'].set_position('zero')
# Eliminate upper and right axes
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
# Show ticks in the left and lower axes only
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')

    ax.stem(np.arange(N) * (2 * np.pi / N), np.abs(dftvalues))
    plt.title('(nicemagspecplot): '+caption)
    plt.xlabel(r'$\hat{\omega}$',fontsize=16,horizontalalignment='right',x=0.95)
    plt.ylabel(ylabel,fontsize=16,horizontalalignment='right',y=0.95)
    plt.show()
    
########################################################################################
#
# function for easy plotting of DFT phase spectrum with centered axis and larger figure
#
#      nicephasespecplot(N,dftvalues,caption,hvsize)
#      N:          number of samples in x[n] and X[k], is equal to the applied DFT length
#      dftvalues:  array with complex-valued DFT coefficient X[k].
#      caption:    caption of the plot (string)
#      hvsize = [hsize,vsize]: array with horizontal width and vertical height of plot. 
#                              Try hvsize = [7,4]
#
#########################################################################################
def nicephasespecplot(N,dftvalues,caption,hvsize,ylabel=r'arg$(X(\hat{\omega}))$'):
    myfigure  = plt.figure(figsize=hvsize)
    ax        = myfigure.add_subplot(1, 1, 1)
# Move left y-axis and bottim x-axis to centre, passing through (0,0)
    ax.spines['left'].set_position('zero')
    ax.spines['bottom'].set_position('zero')
# Eliminate upper and right axes
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
# Show ticks in the left and lower axes only
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')

    ax.stem(np.arange(N) * (2 * np.pi / N), np.angle(dftvalues))
    plt.title('(nicephasespecplot): '+caption)
    plt.xlabel(r'$\hat{\omega}$',fontsize=16,horizontalalignment='right',x=0.95)
    plt.ylabel(ylabel,fontsize=16,horizontalalignment='right',y=0.95)
    plt.show()

# %% [markdown]
"""
<hr style="height:3px; border:none; background-color:blue;">
"""

# %% [markdown]
"""
<!---PYTHON ASSIGNMENT VI.1 ---------------------------------------------------------------------->

<h3 style="color:blue;"> <u>Python Hands-on Assignment VI.1: Phase of the spectrum</u></h3>  
    
<br>
<div style="background-color:#c2eafa">
<br>
<b>Completion requirements for this assignment.</b>
<ul>
<li>Explain the similarities and differences between your spectrum plots and the referred spectra of the class lecture.</li>
<li>Explain how you verified complex conjugate symmetry of the spectrum.</li>
<li>Explain your choice for the value of $y[0]$, and similarities and differences  of the resulting magnitude and phase spectra.</li>
<li>Show and explain the effects of delaying a signal over a number of samples on the resulting magnitude and phase spectra.</li>
<li>Show and explain the effects of left-shifting $x[n]$ over 1 sample.</li>
</ul>
<hr>
</div>

In this assignment we focus on the phase of a signal's spectrum. We consider the DFT of the signal $x[n] = \delta[n] + \delta[n-1] + \delta[n-2]$ and variations of the signal. **Make sure to plot digital radian frequencies on the horizontal axis rather than index numbers of the DFT coefficients.**

**Generate the above signal $x[n]$ in a vector of length 128 and plot $x[n]$. Compute the DFT of $x[n]$, and plot the magnitude of the spectrum.** To plot magnitude and phase plots, you can use the `nicemagspecplot` and `nicephasespecplot` functions defined above.

<br>
"""

# %%
# Write your code here

from numpy.fft import fft as fft
N = 128
# digital radian frequencies
t = np.linspace(-np.pi, np.pi, num = N)

# build the signal
x = np.zeros(N)

indexes = np.arange(1,128,1)
x[0], x[1], x[2] = 1, 1, 1

xdft = np.fft.fft(x,128)

nicephasespecplot(N=N,dftvalues=xdft,caption ='Phase plot',hvsize = [8,6])

nicemagspecplot(N=N,dftvalues=xdft,caption ='Mag plot',hvsize = [8,6])

# %% [markdown]
"""
<br>

**Compare this result with the magnitude of the DTFT computed in class room lecture, of which we reproduce the result below. Describe how your result relates to the DTFT magnitude spectrum $|X(e^{j \hat{\omega})}|$.**

![PA.V.1a.png](graphics/PA.V.1a.png)

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>The plot seems really similair to the classroomplot. The main difference
is that we have plotted solely positive phase and mag values from 0 to 2$\pi$.
Other than that there seems to be little difference. <b>
</div>
"""

# %% [markdown]
"""
<br>

**Verify the complex conjugated symmetry of the DFT coefficients for $\hat{\omega} > \pi$ relative to the DFT coefficients for $\hat{\omega} < \pi$.**

As an example, verify that the 30-th DFT coefficient, corresponding to digital frequency $\hat{\omega} = 30 . \dfrac{2\pi}{N} = \dfrac{60}{128}\pi \approx 0.469\pi $, is the complex conjugated of the 98-th DFT coefficient, corresponding to $\hat{\omega} = 98 . \frac{2\pi}{N} = \frac{196}{128}\pi \approx 1.531 \pi = \underbrace{-0.469\pi}_{symmetry} + \underbrace{2\pi}_{periodicity}$

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">

$x(n) = \delta(n) + \delta(n-1) + \delta(n-2)$

so
$X(\omega) = 1 + e^{-i\omega} + e^{-2i\omega}$
$= e^{-i\omega} e^{i\omega} + e^{-i\omega} + e^{-2i\omega}$
$= (e^{-i\omega} + e^{+i\omega} + 1)\,e^{-i\omega}$
$= (2\cos\omega + 1)\,e^{-i\omega}$

$|X(\omega)| = |2\cos\omega + 1|$

Arg$(X(\omega)) =$ arg$(2\cos(\omega)+1) +$ arg$(e^{-i\omega})$
$=$ arg$(2\cos\omega + 1) - \omega$

$\cos\omega < -\tfrac{1}{2}$ at

$\displaystyle \frac{2\pi}{3} < \omega < \frac{4\pi}{3}$

so Arg$(X(\omega)) = \begin{cases}
\pi - \omega, & \frac{2\pi}{3} < \omega < \frac{4\pi}{3} \\
-\omega, & \text{else}
\end{cases}$

We have $X(\omega) =$ 

$e^{-i\omega}\,(2\cos(\omega)+1) =$

$e^{+i\omega}\,(2\cos(-\omega)+1) =$

$X(-\omega)$  so then

mag is even
phase is odd (even at flip of the cosine)

$
\overline{X(k)} = \overline{\sum_{n=1}^{N} x(n) e^{-i \frac{2\pi}{N} k n}}
= \sum_{n=1}^{N} x(n) e^{+i \frac{2\pi}{N} k n}
= \sum_{n=1}^{N} x(n) e^{-i \frac{2\pi}{N} (N-k) n}
=X(N-k).
$
$
\text{Therefore } X(N-k) \equiv  \overline{X(k)}.
$

So for $k = 30$ and $k = 98$  
and $N = 128$ we have

$\displaystyle \omega_{30} = \frac{2\pi\cdot 30}{128} = \frac{60\pi}{128}$

and

$\displaystyle \omega_{98} = \frac{196\pi}{128}$

For which we know
$X(30) \equiv X(128-30)$
$= X(98)$

holds

</b>
</div>
"""

# %% [markdown]
"""
<br>

**Compute and plot the phase of the spectrum. Compare this result with the phase of the DTFT computed in class room lecture, of which we reproduce the result here. Describe how your result relates to the DTFT phase spectrum $\arg( X(e^{j \hat{\omega}}))$.**
  
![PA.V.1b.png](graphics/PA.V.1b.png)
    
    
<br>
"""

# %%
# Write your code here
from numpy.fft import fft as fft
N = 128

# digital radian frequencies
t = np.linspace(-np.pi, np.pi, num = N)

# build the signal
x = np.zeros(N)
indexes = np.arange(1,128,1)
x[0], x[1], x[2] = 1, 1, 1

xdft = np.fft.fft(x,128)

nicephasespecplot(N=N,dftvalues=xdft,caption ='Phase plot ',hvsize =[8,6])

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>It relates to it by being the same shape but this is the discrete variant
and this one only shows positive phase. you can see the phase is periodic
though.</b>
</div>
"""

# %% [markdown]
"""
<br>

Delay the signal $x[n]$ over one time instance, i.e. right-shift the data in the Python vector as so to implement the following input-output relation:

\begin{equation}
    y[n] = \delta[n-1] * x[n] = x[n-1]
\end{equation}

**Create the signal $y[n]$ in a vector of length 128. Compute the DFT of $y[n]$, and plot the magnitude and phase of the spectrum.**

<br>
"""

# %%
# Write your code here

N = 128

# digital radian frequencies
t = np.linspace(-np.pi, np.pi, num = N)

# build the signal
x = np.zeros(N)
indexes = np.arange(1,128,1)
x[0], x[1], x[2] = 1, 1, 1

xdft = np.fft.fft(x,128)

# shift the bunch to the right
y = np.roll(x,1,0)

ydft = np.fft.fft(y,128)


nicephasespecplot(N=N,dftvalues=ydft,caption ='Phase plot',hvsize = [8,6])

nicemagspecplot(N=N,dftvalues=ydft,caption ='Mag plot',hvsize = [8,6])

# %% [markdown]
"""
<br>

**What value did you use for $y[0]$  and why? What do you observe when comparing the result to the spectrum of $x[n]$?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>We used 0 for y[0] since that seemed to make sense since we just
shifted the input signal to the right... The phase plot is all shifted now. I
researched this a bit: The linear segments of the sawtooth represent the linear phase shift caused by the delay.
This is because of phase wrapping. Aparently there is an extra term due to the
delay and the $arg(y[n]) = arg(X[n]) - \frac{2 \pi*delay}{N}$ </b>
</div>
"""

# %% [markdown]
"""
<br>

**What happens to the phase and magnitude of the spectrum when we delay $x[n]$  over even more time instances (try and show at least two different cases)?**

<br>
"""

# %%
# Write your code here

from numpy.fft import fft as fft

N = 128
# digital radian frequencies
t = np.linspace(-np.pi, np.pi, num = N)

# build the signal
x = np.zeros(N)
indexes = np.arange(1,128,1)
x[0], x[1], x[2] = 1, 1, 1

xdft = np.fft.fft(x,128)

# shift the bunch to the right
y = np.roll(x,5)

ydft = np.fft.fft(y,128)

nicephasespecplot(N=N,dftvalues=ydft,caption =f'Phase plot with a delay of 5',hvsize = [8,6])

nicemagspecplot(N=N,dftvalues=ydft,caption =f'Mag plot with a delay of 5',hvsize = [8 ,6])
y = np.roll(x,20,0)

ydft = np.fft.fft(y,128)

nicephasespecplot(N=N,dftvalues=ydft,caption =f'phase plot with a delay of 20',hvsize = [8 ,6])

nicemagspecplot(N=N,dftvalues=ydft,caption =f'mag plot with a delay of 20',hvsize = [8 ,6])




# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> Because of the large n we jump upsies and downsies a lot in the
phase</b>
</div>
"""

# %% [markdown]
"""
<br>

Rather than delaying the signal $x[n]$ over a positive number of time instances (i.e. right shift), we can also delay the signal over a negative number of time instance, i.e. left shift the vector. For the signal considered in this assignment, we obtain:

\begin{equation}
    y[n] = \delta[n+1] * x[n] = x[n+1] = \delta[n+1] + \delta[n] + \delta[n-1].
\end{equation}


For an infinite-length signal to which we can apply the DTFT, this formulation is perfectly fine. But when working with finite length signals in vectors, the question is where to left-shift the first entry in the vector created earlier in this assignment. **In terms of the above equation, what to do with the signal value $\delta[n+1]$? One solution is to just drop this value. Implement this solution, and compute and plot the magnitude and phase spectrum.**

<br>
"""

# %%
# Write your code here

N = 128
# digital radian frequencies
t = np.linspace(-np.pi, np.pi, num = N)

# build the signal
x = np.zeros(N)

indexes = np.arange(1,128,1)
x[0], x[1], x[2] = 1, 1, 1

# was something else lol
def fft_shifted(x):
    xdft = np.fft.fft(x)
    return xdft
    
# np.fft.fftshift(xdft)


y_dropped = np.zeros_like(x)
y_dropped[:-1] = x[1:]

nicephasespecplot(N=N,dftvalues=fft_shifted(y_dropped),caption ='Phase plot',hvsize = [8,6])

nicemagspecplot(N=N,dftvalues=fft_shifted(y_dropped),caption ='Mag plot',hvsize = [8,6])

# %% [markdown]
"""
<br>

**Compare the result to the earlier computed spectra of $x[n]$. Explain why the solution you implemented above is not acceptable.**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> This result assumes the input delta(n+1) does not exist. this loss of
terms can be seen by the regularity of the mag and phase plot. 
c .</b>
</div>
"""

# %% [markdown]
"""
<br>

Effectively the DFT does not only result in a periodic spectum (over $2\pi$), but it is also implcitly assumes that $x[n]$ is periodic in the time domain over length $N$. Therefore, the correct way of dealing with the  one-sample left-shift of the signal $x[n]$ is to realize that $x[0]$ shifts to the end of the vector that represents $y[n]$, i.e. to $y[127]$. One can easily visualize this by connecting copies of $x[n]$ to its head and tail, and repeating this process. This process of periodic extension, i.e. circularly connecting head and tail of a finite length signal, is always used in combination with DFTs.
    
**Delay the signal  over -1 time instance, effectively left-shifting the signal values by one sample position. Use the above described procedure. Compute the DFT of $y[n]$, and plot the magnitude and phase of the spectrum.**
 
<br>
"""

# %%
# Write your code here

from numpy.fft import fft as fft
N = 128
# digital radian frequencies
t = np.linspace(-np.pi, np.pi, num = N)

# build the signal
x = np.zeros(N)

indexes = np.arange(1,128,1)
x[0], x[1], x[2] = 1, 1, 1

x = np.roll(x,-1)

def fft_shift(x):
    xdft = fft(x)
    return xdft #np.fft.fftshift(xdft)

# y_circular = np.roll(x,-1)

y_circular = x
nicephasespecplot(N=N,dftvalues=fft_shift(y_circular),caption ='Phase plot',hvsize = [8,6])

nicemagspecplot(N=N,dftvalues=fft_shift(y_circular),caption ='Mag plot',hvsize = [8,6])

# %% [markdown]
"""
<br>

**Compare the result to the earlier computed spectra of  $x[n]$. Describe the effect of the periodic extension of the signal.**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> The magplot is as we had expected but the phaseplot seems weird and
circles back around at the edges. That is not so strange, but the periodicity
therof seems off. Explanation math, because it wraps around its equivalent to
delaying as much as the signal length so the speed of the extra term is super
duper fast. <b>
</div>
"""

# %% [markdown]
"""
<hr style="height:3px; border:none; background-color:blue;">
"""

# %% [markdown]
"""
<!---PYTHON ASSIGNMENT VI.2 ---------------------------------------------------------------------->

<div>  
<h3 style="color:blue;"> <u>Python Hands-on Assignment VI.2:  Whistle tone estimation</u></h3>  
    
<br>
<div style="background-color:#c2eafa">
<br>
<b>Completion requirements for this assignment.</b>
<ul>
<li> Show the magnitude spectra for lowest and highest tones in the signal, and explain how you chose the appropriate part of the signal. </li>
<li> Explain how you converted the estimated digital radian frequency to actual frequency in Hz.</li>
<li> Show the plot of the three magnitude spectra in overlay.</li>
</ul>
<hr>
</div>

**Load the audio file** `data/whistle.wav` using the Python command `fs, xx=wv.read('data/whistle.wav')`. **Plot the signal using a proper time axis**, for instance using `nicesignalplot()`. **Listen to the audio file** using the command `display(Audio(xx, rate=fs))`.
</div>

<br>
"""

# %%
# Write your code here

from numpy.fft import fft as fft

fs, xx = wv.read('data/whistle.wav')
time = np.linspace(0,len(xx)/fs,len(xx))
nicesignalplot(scale =time ,values = xx,caption = "hi")


display(Audio(xx,rate = fs))

print(f"The sampling frequncy of the signal is {round(fs,0)} Hz")


# %% [markdown]
"""
<br>

**What is the sampling frequency of the signal.**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> As stated above the sampling frequency is 5500 Hz.</b>
</div>
"""

# %% [markdown]
"""
<br>

**The objective is to estimate the lowest and highest tone in the whistle. To that end, extract (for instance) 512 samples close to the onset of the whistle and put these samples in the vector `xlow`.** Note that the whistle starts only after a delay of around 1 second, hence find out a proper segment of the audio to use. **Similarly extract (for instance) 512 samples close to the end of the whistle and put these samples in the vector `xhigh`. Compute and plot the magnitude of the spectrum of `xlow` and `xhigh`.** Plot the proper digital radial frequencies (rather than DFT coefficient indices) on the horizontal axis of the magnitude spectrum. 
    
<br>
"""

# %%
# Write your code here

from numpy.fft import fft as fft

fs, xx = wv.read('data/whistle.wav')

# the deciding values for the assignment
start_time = 0.85
end_time = len(xx)/fs - 1.20
offset = 0.25     

N = 512  

# calculating indexes of where to sample from
start_index = int((start_time + offset) * fs)
end_index = int((end_time - offset) * fs)

# used to start at the end or the beginning
xlow = xx[start_index : start_index + N]
xhigh = xx[end_index - N : end_index]

# fft for both the beginning and end
dft_xlow = fft(xlow, n = N) 
dft_xhigh = fft(xhigh, n = N) 

# nice plots
nicemagspecplot(N = N,dftvalues = dft_xhigh, caption = 'dft x high', hvsize = [8,6])
nicemagspecplot(N = N,dftvalues = dft_xlow, caption = 'dft x low', hvsize = [8,6])

N_low = len(xlow)
N_high = len(xhigh)

xlow_mag = np.abs(dft_xlow)
xhigh_mag = np.abs(dft_xhigh)

freq_low = np.linspace(0, fs, N, endpoint=False)
freq_high = np.linspace(0, fs, N, endpoint=False)

plt.figure(figsize=(8, 6)) 

plt.plot(freq_low, xlow_mag, label='Low Tone (xlow)')
plt.plot(freq_high, xhigh_mag, label='High Tone (xhigh)')

plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')
plt.title('Magnitude and Spectra')
plt.legend()
plt.grid(True)
plt.xlim(0, 2000)  
plt.show()

# %% [markdown]
"""
<br>

**Please answer <i>all</i> of the following question:** How did you choose which part of the signal to use for the low and high tones? What are the lowest and highest digital frequencies? What are the actual frequencies (in Hz) of the low and the high tones that you hear and how did you calculate this?

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>We choose these by observing from which time on the frequency started
to appear until the frequency and magnitude did not grow anymore. We observed a
lowest tone of around 500hz and a highest tone of around 1900hz.</b>
</div>
"""

# %% [markdown]
"""
<br>

**Verify that you indeed selected the lowest and the highes tone in the whistle signal by plotting the magnitude spectum of the entire whistle signal, and the spectra of `xlow` and `xhigh` in a single figure.** Because plotting with `plt.stem()` is extremely slow for large vectors, use `plt.plot()`. The sample code shows how two example spectra can be plotted into one figure. 

Note: When plotting signals on top of each other, some may appear less visible than others due to scaling. You can scale your signals arbitrarily to make them appear more clearly in the plot.

<br>
"""

# %%
# Write your code here

from numpy.fft import fft

fs, xx = wv.read('data/whistle.wav')


# same values as for the previous assignment
start_time = 0.85
end_time = len(xx)/fs - 1.20
offset = 0.25     

# same setup as well
start_index = int((start_time + offset) * fs)
end_index = int((end_time - offset) * fs)

xlow = xx[start_index : start_index + 512]
xhigh = xx[end_index - 512 : end_index]

N_full = len(xx)
N_low = len(xlow)
N_high = len(xhigh)

# fourier transforms 
XX = fft(xx)
XX_mag = np.abs(XX)

xlow_fft = fft(xlow)
xlow_mag = np.abs(xlow_fft)

xhigh_fft = fft(xhigh)
xhigh_mag = np.abs(xhigh_fft)

# magnitudes normalized 
XX_mag_norm = XX_mag / np.max(XX_mag)
xlow_mag_norm = xlow_mag / np.max(xlow_mag)
xhigh_mag_norm = xhigh_mag / np.max(xhigh_mag)

# axes for them all
freq_full = np.linspace(0, fs, N_full, endpoint=False)
freq_low = np.linspace(0, fs, N_low, endpoint=False)
freq_high = np.linspace(0, fs, N_high, endpoint=False)

# plotting timeee
plt.figure(figsize=(12, 6))

plt.plot(freq_full, XX_mag_norm, label='Full Signal (Normalized)')
plt.plot(freq_low, xlow_mag_norm, label='Low Tone (xlow, Normalized)')
plt.plot(freq_high, xhigh_mag_norm, label='High Tone (xhigh, Normalized)')

plt.xlabel('Frequency (Hz)')
plt.ylabel('Normalized Magnitude')
plt.title('Magnitude Spectra Comparison (Normalized)')
plt.legend()
plt.grid(True)
plt.xlim(0, 2000)
plt.show()

