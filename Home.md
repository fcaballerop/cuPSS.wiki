The cuPSS library is in a very early stage of development but is already capable of solving a wide range of coupled stochastic PDEs.

It does so by numerically integrating PDEs in Fourier space, and thus is particularly good for problems with high order derivatives in which real space formulations might lead to instabilities due to the discretization of gradients.

cuPSS runs natively in CUDA, where 1D or 2D problems are treated as textures. This makes it potentially faster than other packages without this type of hardware acceleration.

### What can it solve?

cuPSS can solve a system of $N$ coupled first order PDEs. If these $N$ PDEs describe the evolution of of $N$ fields $\lbrace\phi_i\rbrace_{i=1}^N$, then the system of equations can be written as

$$
\begin{aligned}
\partial_t \phi_1(k,t) &= F_1[\lbrace\phi_i\rbrace,\lbrace\psi_i\rbrace] + \eta_1 \\
\vdots & \\
\partial_t \phi_N(k,t) &= F_N[\lbrace\phi_i\rbrace,\lbrace\psi_i\rbrace] + \eta_N
\end{aligned}
$$

where each $F_i$ represents the time evolution of each field $\phi_i$, and we allow for the presence of other nondynamic fields $\psi_i$. Likewise, the equations can be deterministic or stochastic, with noise terms $\eta_i$. As a spectral solver, it integrates the equations of motion in Fourier space and thus the equations are written for the fields in Fourier space ( $\phi(k,t)$ ).

Nonlinearities are calculated pseudospectrally to avoid explicitly calculating convolutions in Fourier space. 

See tutorials for example on how to write solvers using cuPSS.