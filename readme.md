# Encoding differences between left and right precentral gyrus in an individual with tetraplegia revealed by simultaneous neural control of two cursors  
Maarten C. Ottenhoff, Ruixiang Li, Tsam Kiu Pun, Hadar Levi-Aharoni, Justin J. Jude, Shane Allcroft, Andrew Dempsey, Alexander Acosta, Bayardo Lacayo, Lucille A. Panagos, Ziv M. Williams, Daniel B. Rubin, Carlos Vargas-Irwin, Leigh R. Hochberg

## Abstract
Most human voluntary actions using the hands and arms involve simultaneous control of both upper limbs, yet it is unclear how this behavior is coordinated within and across the two cerebral hemispheres. It will be valuable to understand the hemispheric encoding of multi-limb behavior toward restoring intuitive, bimanual upper limb function with an intracortical brain-computer interface (iBCI). Here, we demonstrate how neuronal activity in the bilateral precentral gyri from a person with cervical spinal cord injury encodes attempted bimanual movements through simultaneous neural control of two cursors. Decoders calibrated on the motor non-dominant hemisphere resulted in equal success rate compared to using both hemispheres, whereas the motor-dominant hemisphere resulted in significantly less success. Further offline analysis reveals that effector-specific information is preferentially encoded in this participant’s non-dominant hemisphere recordings. Nevertheless, bilateral cortical recordings improve bimanual iBCI performance, forming the basis for restoration of bimanual upper limb functionality.

# About
Code accompanying the manuscript./
Includes a custom python implementation of dPCA. The custom implementation mirrors the original matlab implementation and does produces the same results as the original. For original work, see the readme in `libs/dPCA` or the [original dPCA repo](https://github.com/machenslab/dPCA)/
Includes copy of simnets. For original repo, [see here](https://github.com/DonoghueLab/SIMNETS-Python).

# To run
`git clone https://github.com/mottenhoff/manuscript-bimanual-cursor-bci.git`
`cd into the cloned directory`
`uv sync`\
`uv run run_all.sh`

* Tested on Ubuntu 2022 LTS, but should work on any system.

Running the full code will take a long time due to the individual electrode decoding and chance level calculations in `plot_single_electrode_decoder.py`. These can be turned off or the number of repetitions can be reduced in the main function to reduce run time.

# Notes
When running scripts individually, set `OPENBLAS_NUM_THREADS=1`; multithreaded OpenBLAS makes the single-electrode decoding roughly 40x slower.
