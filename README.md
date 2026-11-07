# NEAT C

This is my attempt on making the NEAT algorithm in C, using the 2002 paper as reference<sup>1</sup>.

This example tries to replicate the XOR function.

With a population of 150, I am able to achieve<sup>2</sup> my goal in around 55 generations (while the paper did it in around 32). I also get around 3 hidden nodes and 14 connections.

If you know anyway I can improve this, please let me know!
<br/>
<br/>

[1] Reference: https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf

[2] By "achieve my goal", I mean the output value closer to the correct bit than the wrong bit.
