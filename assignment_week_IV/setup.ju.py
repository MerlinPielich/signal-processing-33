# %% [markdown]
"""
# Assignments Week IV.<br><br>Complex Exponents and Fourier Series
<hr style="height:1px; border:none; background-color:blue;">

### Useful Information

**In this notebook you will be working on the mandatory assignments for week four of Signal Processing**. In order to complete the notebook you must complete all of the necessary code blocks (labelled with "Write your code here"), and fill in all answer blocks. Each section of the notebook will state the completion criteria, which summarize everything you need to do to complete that section. **If you are stuck on a section in this notebook, it may be beneficial to check the non-mandatory exercises for this week, since they may have content that can help you!**

Mandatory assignments are pass or fail. **If your notebook is incomplete - meaning you did not complete the task required or answer the necessary questions - then you will automatically fail.** So once you finish this notebook, please look through it to make sure you've answered everything!

<hr style="height:1px; border:none; background-color:blue;">

### Objectives
- Find amplitudes and phases of harmonic signals.
- Work with signals as complex exponentials.
- Find and plot the spectra.
- Compute Fourier coefficients and write a signal as a sum of complex exponentials.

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

############################################################################
#
# function for easy plotting of signals with centered axis and lager figure
#
#   nicesignalplot(scale,values,caption)
#      scale:   array with vertical scale values 't' (float)
#      values:  array with signal values 'x(t)' to plot (float or complex, 
#               in latter case .real will be used)
#      caption: caption of the plot (string)
#
############################################################################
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

# %% [markdown]
"""
<!---PYTHON ASSIGNMENT IV.1 ---------------------------------------------------------------------->

<div>  
<h3 style="color:blue;"> <u> Python Hands-on Assignment IV.1: Complex exponents</u></h3>  
    
<br>
<div style="background-color:#c2eafa">
    <br>
    <b>Completion requirements for this assignment.</b>
    <ul>
        <li>Show the magnitude and phase plots of the signal $y(t)$. Give the frequencies of the harmonics.</li>
        <li>Show the magnitude and phase plots of the signal $y[n]$. Give the frequencies of the harmonics.</li>
        <li>Show the plots of $y[n]$ resulting from direct implementation and from the rewritten cosine signals, and compare them.</li>
        <li>Explain the effects of the different phase shifts $\pi/4$, $0.690$, $4\pi$ and $-9\pi/4$ in one sentence per case.</li>
    </ul>
    <hr>
</div>

We consider the time-continuous signal:

\begin{equation}
    y(t) = 3 + e^{j2000t} + e^{-j2000t} - e^{j(7000t + \pi / 3)} - e^{-j(7000t + \pi / 3)}.
\end{equation}

**Visualize the time-continuous signal $y(t)$ for a sufficiently large number of periods.**
    
<i>Note: You can make us of the code fragments presented in the Exercises for Week IV.</i>

</div>
<br>
"""

# %%
# Write your code here
t = np.linspace(0,0.02,5000)
y = np.real(3 + np.e**(2000j*t) + np.e**(-2000j*t) - np.e**((7000j*t + 1j*np.pi / 3)) - np.e**(-(7000j*t + 1j*np.pi / 3)))

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(t, y, label="y(t)", color="blue", linewidth=1)

ax.set_title("Signal y(t)", fontsize=24)
ax.set_xlabel("time in seconds")
ax.set_ylabel("")

ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()

plt.show()

# %% [markdown]
"""
<br>

Next, determine (by hand) the magnitude and phase of the harmonics. In the code block below, **create a variable that contains the complex spectrum of the given signal. Plot the magnitude and phase spectra plot of the signal $y(t)$.** Verify that the magnitude and phase plots are correct by manually calculating them.

<i>Note: As before, you can make us of the code fragments presented in the Exercises for Week IV to help you.</i>

<br>
"""

# %%
# Write your code here#

# frequencies
omegas = np.array([-7000, -2000, 0, 2000, 7000])

# coefficients
spectrum = np.array([
    -np.exp(-1j*np.pi/3),  
     1,                    
     3,                    
     1,                    
    -np.exp(1j*np.pi/3)    
])

# magnitude spectrum
plt.figure()
plt.stem(omegas, np.abs(spectrum)) 
plt.xlabel("Angular frequency (rad/s)")
plt.ylabel("Magnitude")
plt.title("Magnitude Spectrum")

# phase spectrum
plt.figure()
plt.stem(omegas, np.angle(spectrum))
plt.xlabel("Angular frequency (rad/s)")
plt.ylabel("Phase (radians)")
plt.title("Phase Spectrum")

plt.show()

mags = np.abs(spectrum)
phases_rad = np.angle(spectrum)
phases_deg = np.angle(spectrum, deg=True)

print(f"{'ω (rad/s)':>10} | {'Coefficient':>20} | {'|C(ω)|':>7} | {'Phase (rad)':>11} | {'Phase (deg)':>11}")
print("-" * 70)

for w, c, m, pr, pd in zip(omegas, spectrum, mags, phases_rad, phases_deg):
    coeff_str = f"{c.real:.4f}{'+' if c.imag>=0 else '-'}{abs(c.imag):.4f}j"
    print(f"{w:10d} | {coeff_str:>20} | {m:7.2f} | {pr:11.4f} | {pd:11.2f}")

# %% [markdown]
"""
<br>

**What are the frequencies of the harmonics of the given signal?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>since We have f = w / 2pi we have 
−1114.1,−318.3,0,318.3,1114.1 for the coefficients in order of the table above.</b>
</div>
"""

# %% [markdown]
"""
<br>

**Create the following signal in a vector of length 128 (for instance for $y[0] \cdots y[127]$ or for $y[-63] \cdots y[64]$ ):**

\begin{equation}
     y[n] = 3 + e^{j0.2 \pi n} + e^{-j0.2 \pi n} - e^{j(0.7 \pi n + \pi / 3)} - e^{-j(0.7 \pi n + \pi / 3)}
\end{equation}

**Plot the signal using `plt.stem`, and try to see if you can recognize the two harmonics in the signal.** As we have seen before, the signal $y[n]$ should be real-valued, but the limitations of the numerical accuracy may yield very small imaginary components in $y[n]$. These can be ignored in the assignment by plotting the `.real` values of $y[n]$. 

<br>
"""

# %%
# Write your code here
N = 128 
n = np.arange(N)

y = 3 + np.exp(1j * 0.2 * np.pi * n) + np.exp(-1j * 0.2 * np.pi * n) - np.exp(1j * (0.7 * np.pi * n + np.pi/3)) - np.exp(-1j * (0.7 * np.pi * n + np.pi/3))
y = np.real(y)


# phase spectrum
plt.figure()
plt.stem(n,y )
plt.xlabel("nth signal")
plt.ylabel("signal output")
plt.title(" signal ")

plt.show()





# %% [markdown]
"""
<br>

**What are the frequencies of the harmonics (cosines) in $y[n]$?**
<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>
One has a frequency of about 12 and the other one about 20.
</b>
</div>
"""

# %% [markdown]
"""
<br>

**Rewrite by hand the expression for $y[n]$ as a sum of cosine signals.** Create a variable containing the signal as a sum of cosines, and **plot the signal.**

<br>
"""

# %%
# Write your code here

N = 128 
n = np.arange(N)
y = 3+ 2*np.cos(0.2* np.pi *n) - 2*np.cos(0.7* np.pi *n + np.pi/3)
y_old =np.real( 3 + np.exp(1j * 0.2 * np.pi * n) + np.exp(-1j * 0.2 * np.pi * n) - np.exp(1j * (0.7 * np.pi * n + np.pi/3)) - np.exp(-1j * (0.7 * np.pi * n + np.pi/3)))
y = np.real(y)


# phase spectrum
plt.figure()
plt.stem(n,y,'b')
plt.stem(n,y_old,'g')
plt.xlabel("nth signal")
plt.ylabel("signal output")
plt.title(" signal ")

plt.show()


print(f"The sum of the differences between the two signals is {np.sum(np.abs(y- y_old))}")


# %% [markdown]
"""
<br>

Compare the plot that uses sum of cosines to the plot that uses complex exponentials. **Are the two plotted signals the same?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> They are exactly the same. I plotted them over one another and there is not difference. Furthermore, I printed the sum of the differences and it was very small.</b>  
</div>
"""

# %% [markdown]
"""
<br>

Take one of the two result for $y[n]$ from your previous code. **Apply the following phase shifts $\phi$ to the signal $y[n]$:**

\begin{align}
    \phi = & \frac{\pi}{4}, \\
    \phi = & 0.690, \\
    \phi = & 4 \pi, \\
    \phi = & -\frac{9 \pi}{ 4}.
\end{align}

**Plot the time domain signals.**

<br>
"""

# %%
# Write your code here

N = 32 
n = np.arange(N)


phase_shift = np.array([np.pi/4,0.69,4*np.pi,-9*np.pi/4])
colors = ['o','b','r','g']
fig, ax = plt.subplots(figsize=(8, 5))
for i in range(4):

    
    y = 3+ 2*np.cos(0.2* np.pi *(n-phase_shift[i])) - 2*np.cos(0.7* np.pi *(n- phase_shift[i]) + np.pi/3)
    ax.stem(n,y,colors[i],label = f"phase shift of {np.round(phase_shift[i],4)}")

ax.set_title("Signal y(t)", fontsize=24)
ax.set_xlabel("time in seconds")
ax.set_ylabel("")

ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()

# once more in seperate graphs
plt.show()
t = np.linspace(0,0.02,5000)
phase_shift = np.array([np.pi/4,0.69,4*np.pi,-9*np.pi/4])
colors = ['o','b','r','g']
for i in range(4):

        
    fig, ax = plt.subplots(figsize=(8, 5))
    y = 3+ 2*np.cos(0.2* np.pi *(n-phase_shift[i])) - 2*np.cos(0.7* np.pi *(n- phase_shift[i]) + np.pi/3)
    ax.stem(n,y,colors[i],label = f"phase shift of {np.round(phase_shift[i],4)}")
    print(f"the max of phase shift {phase_shift[i]} is {np.max(y)}")
    ax.set_title("Signal y(t)", fontsize=24)
    ax.set_xlabel("time in seconds")
    ax.set_ylabel("")

    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    plt.show()
# %% [markdown]
"""
<br>

**Explain each of the plotted phase shifts using one sentence per plot. How does each of them relate to the original signal?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> These are all linear translations on the x axis. So I don't really knwo what to say about each of them specifically.
Something to note is that the -9/4 one is equivalent to -pi/4 so sortof opposite to the pi/4 one. the 0.69 is nice. the 4pi should be equvalent to just no shift and yeah....

</b> 
</div>
"""

# %% [markdown]
"""
<!---PYTHON ASSIGNMENT IV.2 ---------------------------------------------------------------------->

<div>  
<h3 style="color:blue;"> <u>Python Hands-on Assignment IV.2 Option A: Step counter</u></h3>  
    
<p style="color: #ee5353;"> For Assignment IV.2 there are two options: either option A or option B. <i>Only complete one of the options, not both.</i> </p>

<br>
<div style="background-color:#c2eafa">
    <br>
    <b>Completion requirements for this assignment.</b>
    <ul>
        <li> Create a program that can count the steps for some given walking data. </li>
        <li> Summarize the method you develop in this assignment using 5-10 sentences. Back up the summary using your code.</li>
    </ul>
    <hr>
</div>

We continue the example given in the class room lecture. The file `data/walkingdata.pkl` contains the result of the combined X-Y-Z accelerometers. The sensor data has been sampled at 9.5 Hz. It is known that after standing still for about 5 seconds, the person walks around for about 5 seconds. There is no information about the remaining time (approximately 50 seconds) for which the sensor data has been logged.
    
**Run the following code block to display the walking data.**
    
</div>
<br>
"""

# %%
wdata = np.load("data/walkingdata.pkl",allow_pickle=True)
fs    = 9.5
nicesignalplot(np.arange(0,len(wdata)/fs,1/fs),wdata,'Data in file "walkingdata.pkl".')

print('Note that the signal mean is ',np.mean(wdata), 'Be careful reading the vertical axis.')

# %% [markdown]
"""
<br>

**In the code block below, write a program that counts the number of steps in the given data.** As hints for developing the signal processing steps, we suggest the following.
<br>
<ul>
<li> The data is slightly degraded by noise. You can estimate the severity of the noise degradation by looking at the “standing still” period.</li>
<li> Signal peaks may be due to steps but also to other artifacts. Be careful not to count every peak as a step. Use some kind of threshold to determine which peaks are steps.</li>
<li> Use a linear filter to find a reasonable threshold for detecting steps.</li>
<li> It is known that a "perfect step" (see class room lecture) would result in the following (normalized) signal values: </li>
</ul>
"""

# %% [markdown]
"""
![PA.IV.2.png](graphics/PA.IV.2.png)
"""

# %%
# Write your code here

from scipy.stats import norm

import scipy as sc

# start with linear filter, we will use convolution using a gaussian distribution

# length of the filter
N = 3
n = np.linspace(-N//2+1,N//2,N) 
wdata_min = np.min(wdata)
wdata_max = np.max(wdata)
wdata_normalized = (wdata - wdata_min) / (wdata_max - wdata_min)


# normally distributed filter
normDistr = norm.pdf(n)

# the middle value will be made the only positive value
# to see if its change is significant wrt the other values

normDistr = -normDistr
normDistr[N//2] = -normDistr[N//2]
print(n)
print(normDistr)

y = np.abs(np.convolve(normDistr,wdata_normalized,"same"))
n = np.linspace(0,len(wdata),len(wdata))
plt.stem(n,y)
trash = 0.015
peaks, props = sc.signal.find_peaks(y, threshold=trash)


print("the number of steps are: ")


fig, axs = plt.subplots(2, 1, figsize=(10,8), sharex=True)

axs[0].plot(wdata_normalized, label="Normalized input")
axs[0].set_ylabel("Amplitude")
axs[0].set_title("Input signal")
axs[0].legend()
axs[0].grid(True)


axs[1].plot(y, label="Filtered output")
axs[1].plot(peaks, y[peaks], "rx", label="Peaks")
axs[1].set_title("Filtered signal with detected peaks")
axs[1].set_ylabel("Amplitude")
axs[1].set_xlabel("Sample index")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()









# %% markdown
"""
<br>

**Please provide a 5-10 sentence explanation about how your program works, and state your estimate of the number of steps.** You should use plots to support your explanation. For example, plotting the threshold you use to determine which peaks are steps will make it easier to see how you got your estimate.

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>Your answer goes here.</b>
</div>
"""

# %% [markdown]
"""
<hr style="height:3px; border:none; background-color:blue;">
"""

# %% [markdown]
"""
<!---PYTHON ASSIGNMENT IV.3 ---------------------------------------------------------------------->

<div>  
<h3 style="color:blue;"> <u> Python Hands-on Assignment IV.2 Option_B: COVID-19 prediction</u></h3>  

<p style="color: #ee5353;"> For Assignment IV.2 there are two options: either option A or option B. <i>Only complete one of the options, not both.</i> </p>

<br>
<div style="background-color:#c2eafa">
<br>
<b>Completion requirements for this assignment.</b>
<ul>
    <li> Create an FIR filter to smooth the given COVID data.</li>
    <li> Create an FIR filter to predict future COVID data. </li>
    <li> Compare different FIR filters using the MSE, and justify which filter is best using this data.</li>
</ul>
<hr>
</div>

Since the outbreak of Covid in March 2020, the number of infections and deceased patients have been reported daily. In this assignment we carry out signal processing operations that help to analyse and interpret this data set. The data that we work with covers the period from February 27, 2020 up to and including August 8, 2022, and has been obtained from https://ourworldindata.org/coronavirus-testing#source-information-country-by-country.
    
In this assignment we work with a subset of the full data set. The data can be found here `data/NL-covid-data-patients-deaths 2022.csv`. Each row has two numbers related to one date: the number of reported infections and the number of deceased patients. For simplicity purposes, the date information has been removed. The data set can be read into a two dimensional array and displayed in the following way.
</div>

**Run the code below to display the COVID data.**

<br>
"""

# %%
coviddata    = np.genfromtxt('Data/NL-covid-data-patients-deaths 2022.csv',delimiter=",")
numberofdays = len(coviddata[:,0])
print('Number of days in the data set: ', numberofdays,'\n\n')
nicesignalplot(np.arange(numberofdays),coviddata[:,0],'Number of infections reported per day.')
nicesignalplot(np.arange(numberofdays),coviddata[:,1],'Number of deaths reported per day.')

# %% [markdown]
"""
<br>

The reported numbers show a lot of day-to-day variations that are not indicative of the actual underlying COVID trends but merely random
effects related to the weekdays, weather, technical problems in reporting, and so on. The first step in the processing is to reduce these coincidental day-to-day variations in the reported values $x[n]$.

**Create a FIR filter that reduces the random variations and produces a signal $y[n]$ that better shows the long term trend for the number of infections and number of deaths.** As hints for developing the signal processing steps, we suggest the following.

<ul>
<li> Determine a suitable order of the FIR filter.
<li> Decide if you want to use a causal or non-causal filter on this data.
<li> Determine the FIR filter coefficients in such a way that the signal is smoothed.
<li> The filters for number of infections and number of deaths do not have to be the same.
<li> Visualize the difference between the original and filtered signal to understand what the effect of your filter is.   
</ul> 

When creating your FIR filter, it's important to consider that stronger smoothing removes more random fluctuations but also degrades the underlying trend signal. One way to characterize the quality of the filtered signal is the mean-squared error (MSE) criterium, defined as 
    
\begin{equation}
    {\rm MSE} = \frac{1}{N} \sum_{n=0}^{N-1} (y[n]-x[n])^2
\end{equation} 

where $x[n]$ is the original signal (number of infections), $y[n]$ is the filtered signal, and $N$ is the number of samples. **Compute and report the MSE criterion for different possible choices of the FIR filter order and coefficients.**

<br>
"""

# %%
# Write your code here

# %% [markdown]
"""
<br>

**Please answer <i>all</i> of the following question:** How did you choose the order, causality, and coefficients in your FIR filter(s)? Based off of your MSE calculations, which FIR filter do you think is best? Use your plots in your responses.

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>Your answer goes here.</b>
</div>
"""

# %% [markdown]
"""
<br>

The development of COVID-19 infections have been monitored continously so that the government could take appropriate measures, such as wearing of masks and lock-downs. An important monitoring tool is forward prediction of the number of infections. In other words, based on the number of infections until day $n$ we would like to estimate what the number of infections will be $M$ days into the future, i.e. on day $n+M$. 
    
The general (prediction) FIR filter equation is as follows:
    
\begin{equation}
    y[n+M] =  \sum_{k=0}^{K} h_k x[n-k] \hspace{10mm}M \ge 1.
\end{equation} 
    
where $K$ is the number of past days that are taken into account in the prediction of the number of infections $M$ days ahead.
    
**Create a prediction FIR filter to predict $M$ days ahead, using the best smoothed result $y[n]$ of the previous part of this assignment. Then select $M=1$ and find suitable values for $K$ and the filter coefficients $h_0, \ldots, h_K$. Visualise the predicted signal.**

Similar to the previous part of the assignment, the quality of the prediction can be evaluated by the MSE of $y[n]$ and $x[n]$. **Calculate and report the MSE for the different values of $K$ and filter coefficients $h_k$.**
    
As hints for developing the signal processing steps, we suggest the following.
<ul>
<li> When comparing the predicted signal $y[n]$ with $x[n]$, zoom in onto sample interval [700-800], and make sure you understand the effects you observe.
<li> If you use `np.convolve()`, make sure you have proper alignment of the samples of $y[n]$ with $x[n]$ when visualizing the result and when calculating the MSE.
<li> For $K=2$, try the filter coefficients [h0, h1] = [2.0, -1.0]. This should give a reasonable prediction with approximately MSE = 700,000. 
<li> Better results, i.e. smaller values of MSE, can be achieved with other filter coefficients and larger values of $K$.
<li> If you'd like, you can focus on either the number of infections or the number of deaths. You don't have to work with both pieces of data.
</ul>    

<br>
"""

# %%
# Write your code here

# %% [markdown]
"""
<br>

**Please answer <i>all</i> of the following question:** How did you choose the values for K and the filter coefficients? What is your best result and why do you believe it is the best?

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>Your answer goes here.</b> 
</div>
"""

# %% [markdown]
"""
<br>

**Repeat the above assignment for the case $M=3$.** Based on you experience with $M=1$, find suitable values for $K$ and the filter coefficients $h_0, \ldots, h_K$. **Visualize the results, and calculate and report the MSE for the different values.**
    
As hints we mention the following.
<ul>
<li> Since the value of $M$ is larger, we are attempting to predict further ahead. That is generally more difficult, hence the MSE that one would expect will be larger for the same value of $K$ compared to the case $M=1$.
<li> For $K=2$, try the filter coefficients [h0, h1] = [2.0, -1.0]. This should give a reasonable prediction with approximately MSE = 7,870,000.
</ul>

<br>
"""

# %%
# Write your code here

# %% [markdown]
"""
<br>

**Which filter leads to the best results, and why?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>Your answer goes here.</b>
</div>
"""

# %% [markdown]
"""
<hr style="height:3px; border:none; background-color:blue;">
"""

