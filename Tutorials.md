### Template
The examples folder in the repository has a file `template.cpp` which can be used in the tutorials below.

### Diffusion in two dimensions
This example covers the numerical integration of the equation $\partial_t u(x,t) = D\nabla^2u(x,t)$ in two spatial dimensions. See `examples/diffusion.cpp` for the full code.

As a spectral solver, we must write the equation in Fourier space, so we are solving

$$
\partial_t u(q,t) = -D q^2 u(q,t).
$$

We must first create an evolver, responsible for storing an index of all fields, and evolving the system in time. There are three possible constructors depending on whether the system is 1D, 2D or 3D.
```
evolver system(1, 256, 1.0, 0.1, 100);
evolver system(1, 256, 256, 1.0, 1.0, 0.1, 100);
evolver system(1, 256, 256, 256,
                  1.0, 1.0, 1.0,
                  0.1, 100);
```
For the rest of this tutorial we will use the second option, for a 2D system. The first parameter is either `0` if we want the evolver to run on the CPU, or `1` to run it on the GPU. The next one to three parameters are the size of the system, in this case a $256\times 256$ square lattice. The next one to three parameters are the size of each lattice site, in this case both are $1.0$ and thus this is our unit of measurement. The next parameter is the size of each timestep, in this case $\Delta t = 0.1$, and the last parameter tells the evolver how often to write out data to disk, in this case it will do so every 100 timesteps.

We can now create our fields. In this case there's only one field, $u$
```
system.createField("u", true);
```

The first parameter takes a string for a name the field will be identified with, the second parameter is `true` if the system is dynamic, and `false` if it's not dynamic (not being dynamic in this context means it will not be updated through a time derivative equation, but it will be assigned a value each timestep as a function of other fields). In this case `u` is a dynamic field since it obeys an equation through partial time derivatives so it must be `true`.

The next step is to include the parameters of the model. In the equation above, the only parameter is the diffusion constant $D$, which we can add and assign a value, in this case $D=1.0$, with
```
system.addParameters("D", 1.0);
```

And finally, we add the diffusion equation to solve, written in Fourier space, where `q` is the wavevector
```
system.addEquation("dt u + D*q^2*u = 0");
```

Since the diffusion term is in the left hand side, it will be treated implicitly in time by cuPSS.

The next step is to create an initial state. This can be done in the `real_array` member of the field. This is a `float2` array, used for Fourier transforms, that represents the _complex_ values of $u$ in real space. The second component of which must be then $0$ since it must be real. We create an initial state made of a Gaussian curve (i.e. $u(r,t=0) = A e^{(-|r-r_0|^2/\sigma^2)}$ ):

```
for (int j = 0; j < NY; j++)
{
    for (int i = 0; i < NX; i++)
    {
        int index = j * NX + i;
        system.fields.fieldsMap["phi"]->real_array[index].x = ((float)NX) * std::exp(-(((float)i - (float)NX/2.0f)*((float)i - (float)NX/2.0f) + ((float)j - (float)NY/2.0f)*((float)j - (float)NY/2.0f))/(0.1f * (float)(NX*NX)));
    }
}
```

Next, we need to run `prepareProblem()` on this particular evolver, it will copy the initial condition to GPU memory and precalculate all prefactor matrices:
```
system.prepareProblem();
```

We tell cuPSS to output the field `u` to disk:
```
system.setOutputField("phi", true);
```

And finally we can integrate the equation, in this case for $50000$ timesteps:

```
int steps = 50000;
for (int i = 0; i < steps; i++)
{
    system.advanceTime();
}
```

Compile and run the solver

```
nvcc diffusion.cpp -o diffusion -lcupss -lfftw3f -lcurand -lcufft 
./diffusion
```

A directory called `data` should have been created, and the values of $u$ every 100 timesteps will have been written there. This can now be plotted through any other software:

![](https://github.com/fcaballerop/cuPSS/blob/main/img/diffusion_det.gif)

See [here](https://github.com/fcaballerop/cuPSS/blob/main/examples/diffusion.cpp) for full code.

### Cahn-Hilliard equation

This example will run through the integration of the Cahn-Hilliard equation to illustrate how to include nonlinear terms. The equation, in real and Fourier space, is as follows

$$
\begin{aligned}
\partial_t \phi(r,t) & = \nabla^2\left(a\phi+b\phi^3 - K \nabla^2\phi\right)\\
\partial_t \phi(q,t) & = -(a q^2 + K q^4)\phi(q,t) - b q^2 \mathcal F[\phi(r,t)^3]
\end{aligned}
$$

As in the previous example, we have a single field, and now three parameters:

```
system.createField("phi", true);

system.addParameter("a", -1.0f);
system.addParameter("b", 1.0f);
system.addParameter("k", 4.0f);
```

The equation can be introduced through the `addEquation` function, where the two linear terms can be introduced implicitly (by writing them in the left hand side), and the nonlinearity must be treated explicitly (writing it in the right hand side)
```
system.addEquation("dt phi + ( a *q^2 + k*q^4)*phi= - b* q^2* phi^3 ");
```

We can initialize the system to have a random initial state,
```
system.initializeUniformNoise("phi", 0.01);
```

And finally we can prepare the problem and run the integration
```
system.setOutputField("phi", true);

system.prepareProblem();

int steps = 100000;
for (int i = 0; i < steps; i++)
{
    system.advanceTime();
}
```

![](https://github.com/fcaballerop/cuPSS/blob/main/img/modelb.gif)

See [here](https://github.com/fcaballerop/cuPSS/blob/main/examples/cahn-hilliard.cpp) for the full code.

### Static fields (Cahn-Hilliard + flow = Model H)

Some problems involve fields that do not follow a dynamic equation of the form $\partial_t\psi = \ldots$, but are simply defined statically through the rest of the fields: $\psi = F[\lbrace\phi_i\rbrace,\lbrace\psi_i\rbrace]$.

This can be done by creating a field with `false` in its second argument:

```
system.createField("field_name", false);
```

We can illustrate it with an example, we will consider a Cahn-Hilliard equation, as in the previous section, but now coupled to a flow $v$. This flow is assumed to have a very low Reynolds' number and thus we approximate it as the Stokes' solution to the Navier-Stokes' equation:

$$
\begin{aligned}
\partial_t\phi(x,t) +v\cdot\nabla\phi &= \nabla^2\left(a\phi+b\phi^3 - K \nabla^2\phi\right)\\
0 &= \eta\nabla^2 v - \nabla P + \nabla\cdot\sigma
\end{aligned}
$$

where $\sigma$ is the stress created by gradients of density $\sigma_{ij} = -K(\partial_i\phi\partial_j\phi - \frac{1}{2}\delta_{ij}(\nabla\phi)^2)$. The flow $v$ is assumed as well to be incompressible, which provides an equation for the pressure

$$
0 = q^2P + \partial_i\partial_j\sigma_{ij}
$$

The fields we need in this case, besides $\phi$, are fields for the flow and stress components, as well as the pressure and derivatives of $\phi$, and only one extra component (the viscosity $\eta$)

```
system.createField("phi", true);    // density field
system.createField("iqxphi", false);// gradient of phi in x
system.createField("iqyphi", false);// gradient of phi in y
system.createField("sigxx", false); // stress tensor (xx component)
system.createField("sigxy", false); // stress tensor (xy component)
system.createField("vx", false);    // flow (x component)
system.createField("vy", false);    // flow (y component)
system.createField("P", false);     // pressure

system.addParameter("a", -1.0f);
system.addParameter("b", 1.0f);
system.addParameter("k", 4.0f);
system.addParameter("eta", 1.0f);
```

The equation for all fields are then as follows, where we're using `iqx` and `iqy` for $x$ and $y$ derivatives

```
system.addEquation("dt phi + ( a *q^2 + k*q^4)*phi= - b* q^2* phi^3 -vx*iqxphi - vy*iqyphi");
system.addEquation("iqxphi = iqx*phi");
system.addEquation("iqyphi = iqy*phi");

system.addEquation("sigxx = - 0.5*ka *iqxphi * iqxphi + 0.5*ka*iqyphi*iqyphi");
system.addEquation("sigxy = - ka *iqxphi * iqyphi");

system.addEquation("-q^2*P = (iqx*iqx-iqy*iqy)*sigxx + 2.0 * iqx*iqy*sigxy");

system.addEquation("vx * (friction + eta*q^2) = -iqx*P + iqx*sigxx + iqy*sigxy");
system.addEquation("vy * (friction + eta*q^2) = -iqy*P + iqx*sigxy - iqy*sigxx");
```

See a full version of this code [here](https://github.com/fcaballerop/cuPSS/blob/main/examples/modelh_base.cpp).

### Adding noise

Any field can be made stochastic with the following lines after its creation:

```
system.addNoise("phi", "D");
```

where the first parameter is the name of the field we generate a noise for, and the second parameter describes its variance.

The second argument accepts factor of `q^2n` or `1/q`. For instance, a conserved noise $\eta$ with variance $\langle \eta(q,t)\eta(q',t')=2Dq^2\delta^{(d)}(q+q')\delta(t-t')$ can be implemented by

```
system.addNoise("phi", "D*q^2");
```

### Callback functions

cuPSS can accept callback functions for each field, in both its Fourier and real space values. This callback functions will be called every timestep by the evolver. We show here one example, in order to create noise correlated in space. To create a 2D noise with a correlation length $\lambda$, we can generate a Gaussian white noise, $\eta(q,t)$, and multiply it with a Gaussian filter with variance $\lambda$.

### Changing parameters dynamically

Numerical parameters can be changed during the course of an integration using the evolver method `evolver::updateParameter`. When one `evolver` is created, a file will be saved by default in `data/parameter_list.txt.0`. If parameters are changed, new files will be created with the new parameters `data/parameter_list.txt.X`, where `X` is the timestep at which parameters were changed. `evolver::updateParameter` takes two arguments; the name of the parameter and its new value. For instance, a diffusion equation solver where the diffusion constant is doubled after half of the simulation might look like

```
evolver system(RUN_GPU, NX, NY, 1.0f, 1.0f, 0.1f, 100);
system.createField("phi", true);
system.addParameter("D", 1.0);
system.addEquation("dt phi +D*q^2 = 0");

system.prepareProblem();
system.setOutputField("phi", true);

int steps = 50000;

for (int i = 0; i < steps/2; i++)
    system.advanceTime();
system.updateParameter("D", 2.0);
for (int i = 0; i < steps/2; i++)
    system.advanceTime();
```