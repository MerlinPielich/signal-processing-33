# %% [markdown]
"""
# Assignments Week VIII.<br><br>Signal Processing in Action Option A: Music Fingerprint
<hr style="height:1px; border:none; background-color:blue;">

<p style="color: #ee5353;"> For Week VIII there are two options: either option A or option B. <i>You only need to complete one of these for the mandatory assignments.</i></p>

### Useful Information

**In this notebook you will be working on the mandatory assignments for week eight of Signal Processing**. In order to complete the notebook you must complete all of the necessary code blocks (labelled with "Write your code here"), and fill in all answer blocks. Each section of the notebook will state the completion criteria, which summarize everything you need to do to complete that section. **If you are stuck on a section in this notebook, it may be beneficial to check the non-mandatory exercises for this week, since they may have content that can help you!**

Mandatory assignments are pass or fail. **If your notebook is incomplete - meaning you did not complete the task required or answer the necessary questions - then you will automatically fail.** So once you finish this notebook, please look through it to make sure you've answered everything!

<hr style="height:1px; border:none; background-color:blue;">

### Objectives
- Experience the use of spectra/DFT in real-world computer science applications.
- Learn how to extract relevant features from spectra/DFTs.
- Understand perceptual aspects of signal processing.

<br>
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
#      nicemagspecplot(N,dftvalues,caption,hvsize, [ylabel] )
#      N:          number of samples in x[n] and X[k], is equal to the applied DFT length
#      dftvalues:  array with complex-valued DFT coefficient X[k].
#      caption: caption of the plot (string)
#      hvsize = [hsize,vsize]: array with horizontal width and vertical height of plot. 
#                              Try hvsize = [7,4]
#      ylabel = optional string for naming vertical axis. Default is |X(ω)|.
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
#      nicephasespecplot(N,dftvalues,caption,hvsize, [ylabel] )
#      N:          number of samples in x[n] and X[k], is equal to the applied DFT length
#      dftvalues:  array with complex-valued DFT coefficient X[k].
#      caption:    caption of the plot (string)
#      hvsize = [hsize,vsize]: array with horizontal width and vertical height of plot. 
#                              Try hvsize = [7,4]
#      ylabel = optional string for naming vertical axis. Default is arg(X(ω)).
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

 
<h3 style="color:blue;"> <u>Python Hands-on Assignment VIII.1: Music compression, the essence of MP3</u></h3>  
    
<br>
<div style="background-color:#c2eafa">
<br>
<b>Completion requirements for this assigment.</b>
<ul>
<li>Explain how the choice of $L$ relates to the factor of compression.</li>
<li>Show and explain the pseudocolor plot of the retained non-zero DFT coefficients for three different choices of $L$.</li>
<li>Find out which value of $L$ gives an acceptable audio quality on the given audio sample.</li>
<li>Explain to what extent the choice of $L$ affects audio quality on two different audio samples.
</ul>
<hr>
</div>

We explore the principles of today’s compression algorithms such as mp3, jpeg, and the different mpeg video compression standards. The fundamental observation in all compression methods is that if a signal (music, image, video) is represented in a spectral form (i.e. in the frequency transform domain), many transform coefficient are very small and could be ignored. Hence fewer transform coefficients than samples in the original signal are needed to still get a decent perceptual quality. In most compression standards, a variation on the DFT is used, namely the DCT or Discrete Cosine Transform. In this assignment, we will use the DFT/FFT for the purpose of simplicity.

**Read the music file `data/musicclip.wav` into the array named `mmdata`, and listen to the 10 seconds of music.**

Note: If you're stuck, referring to the exercises for this week will likely help.

<br>
"""

# %%
# Write your code here
musicData = wv.read('data/musicclip.wav')

mmdata = musicData[1]
mmfreq = musicData[0]
print(len(mmdata))
print(f"The frequency of the sample is {mmfreq}")

# %% [markdown]
"""
<br>

**What is the sampling frequency of the music?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>The samping frequency is 44100 Hz.</b>
</div>
"""

# %% [markdown]
"""
<br>

Most compression algorithms work with time segments (frames) or spatial segment (for instance image blocks). We therefore break up the audio into short non-overlapping frames, so that we can process each frame independently. We use as frame length of $N=512$ samples. 

**Convert the audio signal to frames, following the procedure of Python exercise VIII.1. Since we are going to process each frame in the Fourier domain, compute for each frame the DFT. Name the resulting 2-D array of DFT-ed frames `MMFRAMES`.**

<br>
"""

# %%
# Write your code here

musicData = wv.read('data/musicclip.wav')

mmdata = musicData[1]
mmfreq = musicData[0]
# convert signal to pieces of 512

MMFRAMESLENGTH = len(mmdata)//512

MMFRAMES = mmdata[:len(mmdata) - len(mmdata)%512]
# MMFRAMES = np.split(MMFRAMES,512)
# MMFRAMES = np.append([MMFRAMES],[[mmdata[len(mmdata) - len(mmdata)%512:]]])

MMFRAMES = [np.fft.fft(MMFRAMES[i:i+512]) for i in range(0, len(MMFRAMES), 512)]
print(len(MMFRAMES))

mmdataend = np.fft.fft(mmdata[len(mmdata) - len(mmdata)%512:], n = 512)

MMFRAMES = np.append(MMFRAMES, [mmdataend], axis=0)

print(f"The length of time for each frame is approximately: {512/44100:.5f}")

# %% [markdown]
"""
<br>

**What is the length in seconds of each frame?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>So the length of ech frame is about 0.01 seconds.</b>
</div>
"""

# %% [markdown]
"""
""" <br>

We now have the signal available as a collection of spectra computed on a frame-by-frame basis.  Remember that for an $N$-point DFT, we obtain $N/2+1$ unique DFT coefficients, the other $N/2-1$ coefficients can be recovered because of the complex-conjugated symmetry of the spectum. However, whereas each signal samples is real-valued, the DFT coefficients are complex numbers requiring the storage of 2 numbers (real and imaginary part) per DFT coefficient. It seems therefore that in total we have $2.(N/2+1) = N+2 $ numbers to store instead of $N$ samples. However, the DFT coefficient 0 and $N/2$ are always real-valued, ending up with exactly $N$ numbers to store.

**For each frame-based spectrum in `MMFRAMES` we will keep only the $L$ largest DFT coefficients in the range $[0, \cdots, \pi] \equiv [0,\cdots,N/2]$, and ignore all other DFT coefficients by making them zero. What is the factor of compression if we keep only the $L=8$ largest DFT coefficient?**

**Find for each frame the $L$ DFT coefficients that have the largest magnitude in the range $[0,N/2]$.** A suitable Python function is, for instance, `indices=np.argsort()`. **Maintain only these $L$ largest original DFT coefficients, and set all other DFT coefficients to zero.** Notice that each frame will have the largest DFT coefficients in different positions. For instance, in frame 0 the largest two DFT coeffients might be in position 0 and 3, and in frame 1 in position 2 and 8. **Store the resulting DFT spectra (with now many zero DFT coefficients) in a 2-D array named `CMFRAMES`.**

Notice that you also have to deal with the DFT coefficients in the range
$[N/2+1, N-1]$. For instance, if you make DFT-coefficient 2 equal to zero, then
also DFT-coefficient $N-2=510$ must be made equal to zero to maintain the
symmetry property of the spectrum. **An easy way to solve this is by keeping the
$2*L-1$ largest DFT coefficients in the range $[0,N-1]$. Explain why this
solution will work.**

<br>
"""
"""

# %%
# Write your code here
def makeCMFRAMES(L,clipName):
    full_clip_name = clipName + ".wav"
    musicData = wv.read(full_clip_name)
    mmdata = musicData[1]
    mmfreq = musicData[0]
    MMFRAMES = mmdata[:len(mmdata) - len(mmdata)%512]
    MMFRAMES = [np.fft.fft(MMFRAMES[i:i+512]) for i in range(0, len(MMFRAMES), 512)]
    mmdataend = np.fft.fft(mmdata[len(mmdata) - len(mmdata)%512:], n = 512)
    MMFRAMES = np.array(MMFRAMES)
    num_frames, N = MMFRAMES.shape
    CMFRAMES = np.zeros_like(MMFRAMES, dtype=complex)
    keep_count = 2 * L - 1
    for i in range(num_frames):
        spectrum = MMFRAMES[i]
        sorted_indices = np.argsort(np.abs(spectrum))
        largest_indices = sorted_indices[-keep_count:]
        CMFRAMES[i, largest_indices] = spectrum[largest_indices]

    print(f"The number of values in the original:           {len(musicData[1])}")
    print(f"The number of values in the compressed version: {(np.count_nonzero(CMFRAMES.flatten()))}")
    numberOfNonzeroCoefficients = np.count_nonzero(CMFRAMES)
    print(f"The reduction factor is:                        {1/(numberOfNonzeroCoefficients / len(musicData[1]))}")
    return num_frames,mmfreq, CMFRAMES

L = 8
num_frames, frequency, CMFRAMES = makeCMFRAMES(L,"data/musicclip")

# %% [markdown]
"""
<br>

**Please answer the two following question:**
<ul>
    <li>What is the factor of compression if we keep only the $L=8$ largest DFT coefficient? </li>
    <li>Additionally, it is claimed that an easy way to maintain symmetry of the spectrum is to keep the $2*L-1$ largest DFT coefficients in the range $[0,N-1]$. Explain why this solution will work.</li>
</ul>

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>Compression factor is frame_size/(2L-1). So in this case we would have
    512/(2*8-1) = 34. Becuase for every frame  we have L+1 values now. The
    DFT is symmetric (real signal) so if we keep the top half we still have
    the full pairs.</b>
</div>
"""

# %% [markdown]
"""
<br>

The 2-D array `CMFRAMES` contains a compressed version of the music signal, where each frame in the DFT domain is represented by only $L$ non-zero DFT coefficients (plus the corresponding complex conjugated DFT values), rather than all original DFT coefficients.

**An easy way to visualize which non-zero DFT coefficients are maintained is by using a pseudo-color plot of the array `CMFRAMES`.** 
Use the Python command `plt.pcolor(np.log(np.abs(CMFRAMES[0:100,:int(Nframelen/8)].T)+0.001))` to **display the first 512/8 = 128 DFT coefficients of the first 100 frames of the 2-D array `CMFRAMES`.** 
Different pseudo-colors indicate different magnitude/size of DFT coefficients in a frame.

<br>
"""

# %%
# Write your code here
for i in [8,16,32,64]:


    num_frames,frequency,fraems = makeCMFRAMES(i,"data/musicclip")
    
    plt.pcolor(np.log(np.abs(fraems[0:100,:int(num_frames/8)].T)+0.001))
                 
    plt.show()



# %% [markdown]
"""
<br>

**Study and describe the effect of using three different values of $L$. Make sure to display the plot for each value of $L$. Where are the largest DFT coefficients usually located in the spectrum? Are the same DFT coefficients selected in each frame?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>The seperation of the frames are clearly visible. bigger L makes
    bigger coefficients. Bigger usually at the sides. </b>
</div>
"""

# %% [markdown]
"""
<br>

**Carry out an inverse DFT/FFT on each frame of CMFRAMES. Reshape the resulting array of compressed frames into a 1-D audio signal. Listen to the resulting compressed music for different values of $L$.**

<br>
"""

# %%
# Write your code here
for L in [4,8,16,32,64,128,256]:

    num_frames,frequency,CMFRAMES = makeCMFRAMES(L,"data/musicclip")
    reconstructed_frames = np.fft.ifft(CMFRAMES, axis=1).real
    print(f"frame length {len(CMFRAMES[1])}")
    compressed_audio = reconstructed_frames.flatten()
    display(Audio(compressed_audio, rate=int(frequency)))
    wv.write(f'data/musicclip_L{L}.wav', L, compressed_audio.astype(np.float32))


# %% [markdown]
"""
<br>

**Determine which value of $L$ gives an acceptable audio quality and explain why. How large is the compression factor in this case?**

<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b>To be honest, only the last one is acceptable. The others are very
    watery.</b>
</div>
"""

# %% [markdown]
"""
<br>

**Use the compression method that you have implemented in this assignment on other music files** (some are provided in the data set, or you can bring your own music samples), **and on the short speech segment `data/welkom.wav`. Study and describe the effect on the quality of setting different values of $L$.**

<br>
"""

# %%
# Write your code here

files = ["data/welkom", "data/musicclip", "data/querysongs/Query_Call_Me_1"]

for file in files:
    for L in range(32,129,32):
        keep_count = 2 * L - 1
        num_frames,frequency, CMFRAMES = makeCMFRAMES(L,file)
        reconstructed_frames = np.fft.ifft(CMFRAMES, axis=1).real
        mmdata = CMFRAMES
        compressed_audio = reconstructed_frames.flatten()
        compressed_audio /= np.max(np.abs(compressed_audio))
        for i in range(len(mmdata)):
            spectrum = mmdata[i]
            largest_indices = np.argsort(np.abs(spectrum))[-keep_count:]
            CMFRAMES[i, largest_indices] = spectrum[largest_indices]

        reconstructed_frames = np.fft.ifft(CMFRAMES, axis=1, n=512).real
        compressed_audio = reconstructed_frames.flatten()
        print("------                       ------")
        print(f"Listening to compressed music of file {file} with L={L}")
        display(Audio(compressed_audio, rate=frequency))

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> for the welkom one it does not really matter too much. For the others
    you still hear its shit</b>
</div>
"""

# %% [markdown]
"""
<hr style="height:3px; border:none; background-color:blue;">
"""

# %% [markdown]
"""
"""
<!---PYTHON ASSIGNMENT VIII.2 ---------------------------------------------------------------------->
  
<h3 style="color:blue;"> <u>Python Hands-on Assignment VIII.2:  Music identification, at the core of Shazam & more</u></h3>  
  
<br>
<div style="background-color:#c2eafa">
<br>
<b>Completion requirements for this assigment.</b>
<ul>
<li>Show the fingerprints for one of the given music samples.</li>
<li>Determine which song is represented by the fingerprint `data/fingerprint.pkl`. Show the BER for each of the music clips in relation to the unknown music clip.</li>
<li>Explain how you would set a BER threshold to recognize a song in the given dataset..</li>
</ul>
<hr>
</div>

**In this assignment you will implement the basics of online music identification services such as Shazam, SoundHound, Tunatic, and Nabbit.** Music identification is based on comparing the spectrum of the query music to a database of spectra of known songs. The best matching spectrum determines which song is identified. Online music identification often involves identifying songs independently of the specific recording device, performance, artist, or even versions of the song. Here, we will focus on the problem that involves different versions of the same reference recording.

Like the compression in previous assignment, music identification is based on processing short frames of music. The way these frames are selected and which frequencies are represented in the spectrum is critical to the success of music identification. In this assignment we will take the simplest case and ignore many practical engineering issues.

Rather than storing the spectrum of the songs, a highly compact binary representation is derived from the spectrum and stored, usually called the <i>fingerprint</i> of the music. In this assignment you are given a precomputed audio-fingerprint and 25 songs (actually 5 different songs, plus 4 degraded versions of each song). The challenge is to determine which of the song(s) correspond(s) to the given fingerprint.

**The following songs are given to you; all songs have a sampling rate of 22.05 kHz, and are stored as wav-files in the directory `data/querysongs`.** The compression of the files indicated by `_4` and `_5` has been done with the technique of Python assignment VIII.1.

![PA.VII.2%28i%29.png](graphics/PA.VII.2%28i%29.png)

**The music identification that we develop operates with non-overlapping frames of $N=512$ samples each. If you have not done so, carry out Python exercise VIII.1, such that you can convert any of the above songs into a $M \times N$ array `xx`.** For the purpose of this assignment, `N=512` (the DFT/FFT will be over $N = 512$ samples) and `M = 257` (we have 257 non-overlapping frames). These array dimensions match exactly with the number of samples (namely, 131584 samples) in the audio files. 

**Load one of the audio files into `xx`, listen to the music, convert the music into an array of $M$ frames,  each of length $N$. Apply the DFT to each frame to obtain a spectrum per frame, stored as the array `XX`.** The fingerprints of the songs will be computed on the magnitude spectrum of each frame. Therefore **compute the magnitude of the spectum per frame. Display the resulting spectrogram using a pseudo-color plot.**

<br>
"""
"""

# %%
# Write your code here

musicfiles = ['data/querysongs/Query_Call_Me_1.wav','data/querysongs/Query_Call_Me_2.wav',\
              'data/querysongs/Query_Ball_Me_3.wav','data/querysongs/Query_Call_Me_4.wav',\
              'data/querysongs/Query_Ball_Me_5.wav',\
              'data/querysongs/Query_Bet_Lucky_1.wav','data/querysongs/Query_Get_Lucky_2.wav',\
              'data/querysongs/Query_Bet_Lucky_3.wav','data/querysongs/Query_Get_Lucky_4.wav',\
              'data/querysongs/Query_Bet_Lucky_5.wav',\
              'data/querysongs/Query_Bcream_Shout_1.wav','data/querysongs/Query_Scream_Shout_2.wav',\
              'data/querysongs/Query_Bcream_Shout_3.wav','data/querysongs/Query_Scream_Shout_4.wav',\
              'data/querysongs/Query_Bcream_Shout_5.wav',\
              'data/querysongs/Query_Bocked_Out_1.wav','data/querysongs/Query_Locked_Out_2.wav',\
              'data/querysongs/Query_Bocked_Out_3.wav','data/querysongs/Query_Locked_Out_4.wav',\
              'data/querysongs/Query_Bocked_Out_5.wav',\
              'data/querysongs/Query_Blurred_Lines_1.wav','data/querysongs/Query_Blurred_Lines_2.wav',\
              'data/querysongs/Query_Blurred_Lines_3.wav','data/querysongs/Query_Blurred_Lines_4.wav',\
              'data/querysongs/Query_Blurred_Lines_5.wav']
for file in musicfiles:
    mmdata = wv.read(file)[1]
    print(mmdata)

    MMFRAMESLENGTH = len(mmdata)//512


    MMFRAMES = [np.fft.fft(mmdata[i*512:(i+1)*512],512) for i in range(MMFRAMESLENGTH)]
    print(len(MMFRAMES))

    MMFRAMES = np.array(MMFRAMES)
    num_frames, N = MMFRAMES.shape

    MAGMFRAMES = np.zeros_like(MMFRAMES, dtype=complex)

    L = 8
    keep_count = 2 * L - 1

    MAGMFRAMES = np.abs(MMFRAMES)



    plt.figure(figsize=(10, 6))
    plt.pcolormesh(np.log1p(MAGMFRAMES.T))
    plt.xlabel("Frame index")
    plt.ylabel("Frequency bin")
    plt.title("Log-magnitude spectrogram")
    plt.colorbar(label="Log magnitude")
    plt.show()

# %% [markdown]
"""
<br>

Rather than working with the magnitudes of the individual DFT/FFT coefficients, the coefficients are grouped together into 17 bands according to the so-called Bark-scale. The Bark-scale is a psychoacoustic scale proposed in 1961 by researchers of the subjective human auditory properties. The original scale represents the human auditory system in 24 critical bands of hearing. Essential to the Bark (and later proposed) scale is that it is a logarithmic scale in frequency. To obtain a 17 band Bark-scale, the first 257 (unique) DFT coefficients of a 512-point DFT are combined in the following way.

![PA.VII.2%28ii%29.png](graphics/PA.VII.2%28ii%29.png)

The above mapping from DFT coefficient number to Bark scale band is available in the numpy array `data/bark_scale_band_id.pkl`. **Load this file into an array named `BarkScaleBandID` using the command `np.load()`. Verify the correspondence of the loaded array `BarkScaleBandID` to the above table.**

<br>
"""

# %%
# Write your code here

BSB = np.load('data/bark_scale_band_id.pkl')

print(BSB)

# %% [markdown]
"""
r"""
<br>

**For each frame, add the (magnitude of the) DFT coefficients that belong to the same Bark-scale band, yielding a array with 17 values for each frame.** These values are called Bark-scale energies. Make use of the array `BarkScaleBandID`. **Store the resulting $M \times 17$  Bark-scale energies as a 2D array `BB`. Display the resulting Bark-scale energies using a pseudo-color plot.**

<br>
"""
"""

# %%
# Write your code here
mmdata = musicfiles[0]
mmdata = wv.read(musicfiles[0])[1]

mmdata = musicfiles[0]
mmdata = wv.read(musicfiles[0])[1]
MMFRAMESLENGTH = len(mmdata)//512
MMFRAMES = [np.fft.fft(mmdata[i*512:(i+1)*512],512) for i in range(MMFRAMESLENGTH)]
MMFRAMES = np.array(MMFRAMES)
num_frames, N = MMFRAMES.shape
MAGMFRAMES = np.zeros_like(MMFRAMES, dtype=complex)
MAGMFRAMES = np.abs(MMFRAMES)
BSBFRAMES = np.zeros(shape=[num_frames,17])
for count, frame in enumerate(MAGMFRAMES):
    BSBFRAME = np.zeros(17)

    for i in range(257):
       BSBFRAME[BSB[i]] += frame[i]

    BSBFRAMES[count] = BSBFRAME

plt.figure(figsize=(10, 6))
plt.pcolormesh(np.log1p(BSBFRAMES.T))
plt.xlabel("Frame index")
plt.ylabel("bark band")
plt.title("Log-bark spectrogram")
plt.colorbar(label="Log magnitude")
plt.show()

# %% [markdown]
"""
<br>

**The Bark-scale energies obtained are now converted/compressed into a binary representation.** This representation has been chosen such that it is efficient for database queries and such that it is invariant to changes in loudness and some forms of degradations. The conversion/compression yields a $M \times 16$ elements binary fingerprint in two steps:

**The difference between neighboring Bark-scale energies is computed**, first in the frequency dimension and next in the temporal dimension. If $B(m,n)$ represents the 257x17 array `BB`, then the Bark-scale energy differences $e(m,n)$ are computed as follows: (for $m=0,\cdots,M-1, n=0,\cdots,16$):

\begin{equation}
   e(m,n) = \underbrace{\underbrace{(B(m+1,n+1)-B(m+1,n))}_{\mbox{difference between two neighboring} \\ \mbox{ bark scale band energies in frame m+1}}
   -\underbrace{((B(m,n+1)-B(m,n))}_{\mbox{difference between two neighboring} \\ \mbox{ bark scale band energies in frame m}}}_{\mbox{difference between two neighboring frames m+1 and m in same bark scale band n }} 
\end{equation}
<br>

**From this $M \times 16$ array, the values of the binary fingerprint are computed as follows:**

\begin{equation}
   b(m,n) = \left\{ \begin{array}{ll} 1 & \mbox{if } e(m,n) \ge 0, \\ 
                                      0 & \mbox{if } e(m,n) < 0, \end{array} \right.\quad
                                      \mbox{for } m=0,\cdots,M-1, n=0,\cdots,16.
\end{equation}

**Implement the above two operations, and compute the fingerprints for the loaded music clip. Display the fingerprint using a pseudo-color plot.** An example of the computed binary fingerprint is shown in the figure.

![PA.VII.2%28iii%29.png](graphics/PA.VII.2%28iii%29.png)
    
<br>
"""

# %%
# Write your code here

B = BSBFRAMES  

dB_freq = B[:, 1:] - B[:, :-1]  

e = dB_freq[1:, :] - dB_freq[:-1, :] 

fingerprint = (e >= 0).astype(int) 

plt.figure(figsize=(10, 5))
plt.pcolormesh(fingerprint.T, cmap='gray_r')  
plt.xlabel("Frame index (time)")
plt.ylabel("Bark-band difference index")
plt.title("Binary Fingerprint (M x 16)")
plt.show()

# %% [markdown]
"""
r"""
<br>

You are now given a fingerprint of an unknown piece of music. **Load this $256 \times 16$ fingerprint from the file `data/fingerprint.pkl`. Compare the loaded fingerprint with the fingerprints computed from each of the 25 music clips (listed in the above table). Count the number of differences $D$ between the fingerprint pairs, and compute the Bit Error Rate (BER)** as $ BER=\frac{D}{256 \times 16}$. Make sure to show the BER for each music clip.

<br>
"""
"""

# %%
# Write your code here
import os

def compute_fingerprint(filepath):
    fs, x = wv.read(filepath)
    x = x.astype(float)
    N = 512
    num_frames = len(x) // N

    frames = np.array([np.fft.fft(x[i*N:(i+1)*N]) for i in range(num_frames)])
    mag = np.abs(frames[:, :257])  # unique half

    BSB = np.load("data/bark_scale_band_id.pkl")
    BB = np.zeros((num_frames, 17))
    for m in range(num_frames):
        for i in range(257):
            BB[m, BSB[i]] += mag[m, i]

    dB_freq = BB[:, 1:] - BB[:, :-1]
    e = dB_freq[1:, :] - dB_freq[:-1, :]
    fingerprint = (e >= 0).astype(int)
    
    if fingerprint.shape[0] > 256:
        fingerprint = fingerprint[:256, :]
    elif fingerprint.shape[0] < 256:
        pad = 256 - fingerprint.shape[0]
        fingerprint = np.pad(fingerprint, ((0, pad), (0, 0)))

    return fingerprint

unknown_fp = np.load("data/fingerprint.pkl")


musicfiles = [
    'data/querysongs/Query_Call_Me_1.wav', 'data/querysongs/Query_Call_Me_2.wav',
    'data/querysongs/Query_Call_Me_3.wav', 'data/querysongs/Query_Call_Me_4.wav',
    'data/querysongs/Query_Call_Me_5.wav',
    'data/querysongs/Query_Get_Lucky_1.wav', 'data/querysongs/Query_Get_Lucky_2.wav',
    'data/querysongs/Query_Get_Lucky_3.wav', 'data/querysongs/Query_Get_Lucky_4.wav',
    'data/querysongs/Query_Get_Lucky_5.wav',
    'data/querysongs/Query_Scream_Shout_1.wav', 'data/querysongs/Query_Scream_Shout_2.wav',
    'data/querysongs/Query_Scream_Shout_3.wav', 'data/querysongs/Query_Scream_Shout_4.wav',
    'data/querysongs/Query_Scream_Shout_5.wav',
    'data/querysongs/Query_Locked_Out_1.wav', 'data/querysongs/Query_Locked_Out_2.wav',
    'data/querysongs/Query_Locked_Out_3.wav', 'data/querysongs/Query_Locked_Out_4.wav',
    'data/querysongs/Query_Locked_Out_5.wav',
    'data/querysongs/Query_Blurred_Lines_1.wav', 'data/querysongs/Query_Blurred_Lines_2.wav',
    'data/querysongs/Query_Blurred_Lines_3.wav', 'data/querysongs/Query_Blurred_Lines_4.wav',
    'data/querysongs/Query_Blurred_Lines_5.wav'
]


BERs = []

for path in musicfiles:
    fp = compute_fingerprint(path)
    D = np.sum(fp != unknown_fp)       
    BER = D / (256 * 16)
    BERs.append(BER)
    print(f"{os.path.basename(path)}: BER = {BER:.4f}")

plt.figure(figsize=(12, 4))
plt.bar(range(len(BERs)), BERs)
plt.xticks(range(len(BERs)), [os.path.basename(f) for f in musicfiles], rotation=90)
plt.ylabel("Bit Error Rate (BER)")
plt.title("BER comparison with unknown fingerprint")
plt.tight_layout()
plt.show()

best_match_idx = np.argmin(BERs)
print(f"Best match: {musicfiles[best_match_idx]} (BER = {BERs[best_match_idx]:.4f})")

# %% [markdown]
"""
<br>

**Please answer <i>all</i> of the following question:** From which song was the fingerprint `data/fingerprint.pkl` computed (refer to the BER values in your answer)? How well can a degraded version of the song be recognized? If you would need to build a detector that decides on basis of the BER if a song is recognized, which BER threshold would you choose for the detector and <i>why</i>?
    
<br>
"""

# %% [markdown]
"""
<div class="alert alert-block alert-success">
    <b> I would chooose something below 0.3 probably.</b>
</div>
"""

# %% [markdown]
"""
<hr style="height:3px; border:none; background-color:blue;">
"""

