"""
Embedded Python Blocks:

Each time this file is saved, GRC will instantiate the first class it finds
to get ports and parameters of your block. The arguments to __init__  will
be the parameters. All of them are required to have default values!
"""

import numpy as np
from gnuradio import gr


class blk(gr.sync_block):  # other base classes are basic_block, decim_block, interp_block
    """Embedded Python Block example - a simple multiply const"""

    def __init__(self, N=1024, samplerate=44100, silence_rms_threshold=0.2, spectrum_mag_threshold=2.):  # only default arguments here
        """arguments to this function show up as parameters in GRC"""
        gr.sync_block.__init__(
            self,
            name='MY DTMF Decoder',   # will show up in GRC
            in_sig=[(np.float32, N)],
            out_sig=[np.float32, (np.float32, N), (np.float32, 8)]
        )
        # if an attribute with the same name as a parameter is found,
        # a callback is registered (properties work, too).

        self.N = N # FFT len
        self.samplerate = samplerate
        self.silence_rms_threshold = silence_rms_threshold
        self.spectrum_mag_threshold = spectrum_mag_threshold

        self.silence_count = 0
        self.key = -1
        self.prev_key = -1

        self.KEYPAD = [['1', '2', '3', 'A'],
                       ['4', '5', '6', 'B'],
                       ['7', '8', '9', 'C'],
                       ['*', '0', '#', 'D']]


        freq = np.arange(0, self.N) / self.N * self.samplerate # FFT freqs

        FREQS = [697, 770, 852, 941, 1209, 1336, 1477, 1633] # DTMF tones
        self.FREQS_IND = np.argmin(np.abs(freq - np.array(FREQS).reshape(-1, 1)), axis=1)  # DTMF tones index in freq array

        self.window = np.blackman(self.N)#.reshape(1, -1) # used for windowing each input before calculating spectrum of input

    def work(self, input_items, output_items):
        
        # Xmag = input_items[0]

        x = input_items[0] # shape = (Batch, N)
        BATCH_SIZE = x.shape[0]
        # print('input shape:', len(input_items), input_items[0].shape)

        ## Silence gate
        rms = np.sqrt(np.mean(x ** 2, axis=1))
        not_silent = ~ (rms < self.silence_rms_threshold)
        # print(rms)
        # print('sum not silence', np.sum(not_silent))
        
        Xmag = np.zeros(shape=(BATCH_SIZE, self.N), dtype=float)
        if np.any(not_silent):
            ## Spectrum
            X = np.fft.fft(x[not_silent, :] * self.window, axis=1)
            
            Xmag[not_silent, :] = np.abs(X)
            
            # selecting low and high freqs
            rows = Xmag[:, self.FREQS_IND[:4]] # low freqs
            cols = Xmag[:, self.FREQS_IND[4:]] # high freqs


            ## Thresholding DTMF tones magnitude in spectrum
            row_any = np.any(rows > self.spectrum_mag_threshold, axis=1)
            col_any = np.any(cols > self.spectrum_mag_threshold, axis=1)

            # finding inputs that contain DTMF tones
            is_exist = (row_any & col_any) & not_silent
            # print(is_exist)
            
            # finding index of max magnitude of high and low freqs
            res = np.zeros(shape=(rows.shape[0], 2), dtype=int)
            res[is_exist, 0] = np.argmax(rows[is_exist, :], axis=1) 
            res[is_exist, 1] = np.argmax(cols[is_exist, :], axis=1)

            for i in range(res.shape[0]):
                if is_exist[i]:
                    self.silence_count = 0
                    ri, ci = res[i]

                    self.key = self.KEYPAD[ri][ci]
                    if self.key != self.prev_key:
                        print(self.key)
                        self.prev_key = self.key
                else:
                    self.silence_count += 1
                    if self.silence_count >= 2:
                        self.key = -1
                        self.prev_key = -1
        
        output_items[0][:] = rms
        output_items[1][:] = Xmag
        output_items[2][:] = Xmag[:, self.FREQS_IND]

        return len(output_items[0])
