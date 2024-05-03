### Template
The examples folder in the repository has a file `template.cpp` which can be used in the tutorials below.

### Diffusion in two dimensions
This example covers the numerical integration of the equation $\partial_t u(x,t) = D\nabla^2u(x,t)$ in two spatial dimensions. See `examples/diffusion.cpp` for the full code.

As a spectral solver, we must write the equation in Fourier space, so we are solving

$$
\partial_t u(k,t) = -D k^2 u(k,t).
$$

We must first create an evolver, responsible for storing an index of all fields, and evolving the system in time.
```
evolver system(1, 256, 256, 1.0f, 1.0f, 0.1f, 100);
```
The first parameter is either `0` if we want the evolver to run in the integrator on the CPU, or `1` to run it on the GPU. The next two parameters are the size of the system, in this case a $256\times 256$ square lattice. The next two parameters are the size of each lattice site, in this case both are $1.0$ and thus this is our unit of measurement. The next parameter is the size of each timestep, in this case $\Delta t = 0.1$, and the last parameter tells the evolver how often to write out data to disk, in this case it will do so every 100 timesteps.

We can now create our fields. In our case there's only one field, $u$
```
system.createField("u", true);
```

The first parameter takes a string for a name the field will be identified with, the second parameter is `true` if the system is dynamic, and `false` if it it's not dynamic (not being dynamic in this context means it will not be updated through a time derivative equation, but it will be assigned a value each timestep as a function of other fields). In this case `u` is a dynamic field so it must be `true`.

The next step is to include the parameters of the model. In the equation above, the only parameter is the diffusion constant $D$, which we can add and assign a value, in this case $D=1.0$, with
```
system.addParameters("D", 1.0);
```

And finally, we add the diffusion to solve
```
system.addEquation("dt u + D*q^2*u = 0");
```

Since the diffusion term is in the left hand side, it will be treated implicitly by cuPSS

The next step is to create an initial state. This can be done in the `real_array` member of the field. This is a `float2` array, used for Fourier transforms, that represents the _complex_ values of $u$ in real space. The second component of which must be then $0$ since it must be real. We create an initial state made of a Gaussian curve:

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
system.fieldsMap["phi"]->outputToFile = true;
```

And finally we can integrate the equation, in this case for $50000$ timesteps:

```
int steps = 50000;
for (int i = 0; i < steps; i++)
{
    system.advanceTime();
}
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

To this field we can add terms or implicit terms as for a dynamic field, and its value will be assigned each time step according to

$$
\psi(k,t)\left(\sum \text{ implicit terms}\right) = \sum \text{ explicit terms}
$$

If there are no implicit terms, then the parenthesis on the l.h.s. is implicitly $1$. We can illustrate it with an example, we will consider a Cahn-Hilliard equation, as in the previous section, but now coupled to a flow $v$. This flow is assumed to have a very low Reynolds' number and thus we approximate it as the Stokes' solution to the Navier-Stokes' equation:

$$
\begin{aligned}
\partial_t\phi(x,t) = \nabla^2\left(a\phi+b\phi^3 - K \nabla^2\phi\right)
0 = \eta\nabla^2 v - \nabla P + \nabla\cdot\sigma
\end{aligned}
$$

where $\sigma$ is the stress created by gradients of density $nabla\phi$. The flow $v$ is assumed as well to be incompressible, which allows to eliminate the pressure $P$ and formally solve $v$ in Fourier space:

$$
v_i(k) = \frac{1}{\eta k^2}\left(\delta_{ij} - \frac{k_i k_j}{k^2}\right)\partial_k\sigma_{jk}
$$

This equation defines the value of $v_i$ as a static field. The solver can implement this by first creating a number of static fields that will be useful

```
system.createField("iqxphi", false);// gradient of phi in x
system.createField("iqyphi", false);// gradient of phi in y
system.createField("sigxx", false); // stress tensor (xx component)
system.createField("sigxy", false); // stress tensor (xy component)
system.createField("vx", false);    // flow (x component)
system.createField("vy", false);    // flow (y component)
system.createField("wxy", false);   // vorticity
system.createField("phi", true);    // density field
```

The gradients of phi and vorticity can be defined simply
```
system.createTerm("iqxphi", {{1.0f, 0, 1, 0, 0}}, {"phi"});
system.createTerm("iqyphi", {{1.0f, 0, 0, 1, 0}}, {"phi"});

system.createTerm("wxy", {{0.5f, 0, 1, 0, 0}}, {"vy"});
system.createTerm("wxy", {{-0.5f, 0, 0, 1, 0}}, {"vx"});
```

The stress components can be written by expanding the divergence of the stress $\partial_j\sigma_{ij} = \phi\partial_i\mu$, which creates the following terms

```
system.createTerm("sigxx", {{-ka/2.0f}}, {"iqxphi", "iqxphi"});
system.createTerm("sigxx", {{ka/2.0f}}, {"iqyphi", "iqyphi"});
system.createTerm("sigxy", {{-ka}}, {"iqxphi", "iqyphi"});
```

Finally, expanding the equation for the flow written above, we can write its terms as follows:

```
system.fields[4]->implicit.push_back({eta, 1, 0, 0, 0});
system.fields[5]->implicit.push_back({eta, 1, 0, 0, 0});
pres iqx = {1.0f, 0, 1, 0, 0};
pres iqy = {1.0f, 0, 0, 1, 0};
pres miqy = {-1.0f, 0, 0, 1, 0};
pres miqy3 = {-1.0f, 0, 0, 3, 2};
pres iqx3 = {1.0f, 0, 3, 0, 2};
pres iqx2iqy = {1.0f, 0, 2, 1, 2};
pres miqxiqy2 = {-1.0f, 0, 1, 2, 2};
pres iqxiqy2 = {1.0f, 0, 1, 2, 2};
system.createTerm("vx", {iqx, iqx3, miqxiqy2}, {"sigxx"});
system.createTerm("vx", {iqy, iqx2iqy, iqx2iqy}, {"sigxy"});
system.createTerm("vy", {miqy, miqy3, iqx2iqy}, {"sigxx"});
system.createTerm("vy", {iqx, iqxiqy2, iqxiqy2}, {"sigxy"});
```

See a full version of this code [here](https://github.com/fcaballerop/cuPSS/blob/main/examples/modelh.cpp).

### Adding noise

Any dynamic field can be made stochastic with the following lines after its creation:

```
system.fields[i]->isNoisy = true;
system.fields[i]->noiseType = GaussianWhite;
system.fields[i]->noise_amplitude = pres;
```

So far only `GaussianWhite` is supported as a noise type, which mean the noise on the equation, as can be read here, has delta correlations in space and time. The `noise_amplitude` member is a prefactor structure that is multiplied to the noise each timestep. For instance, a conserved noise, with variance $\langle \eta(k,\omega)\eta(k',\omega')\rangle = 2Dk^2\delta(k+k')\delta(\omega+\omega')$ can be modeled with a `noise_amplitude = {D, 1, 0, 0, 0}`.

### Boundary conditions

### Parser

A simpler way to introduce equations is offered through a parser in the `evolver` class. See `examples/modelh_parser.cpp` and `examples/modelb_parser.cpp`.

To use it, one must first introduce all numerical parameters through the function `evolver::addParameter(std::string, float)`, which takes the parameter name and value. 

Equations can be added through `evolver::addEquation(std::string)`. For dynamic fields, the equation string must be of the form

```dt field_name + linear terms of field_name = rest of the terms```

The initial `dt` will be interpreted as a time derivative. For nondynamic terms, they can be written as 

```field_name *implicit factors = rest of terms```

Reserved terms for wavelength forms are `q`, so that `-q^2` would represent a Laplacian, `iqx` and `iqy` are Fourier transform of derivatives w.r.t. $x$ and $y$, and `1/q` represents a $1/|q|$.
For example, our solver for model B as written above becomes

```
system.createField("phi", true);

system.addParameter("a", -1.0f);
system.addParameter("b",  1.0f);
system.addParameter("k",  4.0f);

system.addEquation("dt phi + (a*q^2 + k*q^4) * phi = -b * q^2 *phi^3");
```

The solver for model H becomes as written above becomes

```
system.createField("phi", true);
system.createField("iqxphi", false);
system.createField("iqyphi", false);
system.createField("sigxx", false);
system.createField("sigxy", false);
system.createField("vx", false);
system.createField("vy", false);

system.addParameter("a", -1.0f);
system.addParameter("b", 1.0f);
system.addParameter("k", 4.0f);
system.addParameter("eta", 1.0f);
system.addParameter("friction", 0.0f);
system.addParameter("ka", 4.0f);

system.addEquation("dt phi + ( a *q^2 + k*q^4)*phi= - b* q^2* phi^3 -vx*iqxphi - vy*iqyphi");
system.addEquation("iqxphi = iqx*phi");
system.addEquation("iqyphi = iqy*phi");
system.addEquation("sigxx = - 0.5*ka *iqxphi * iqxphi + 0.5*ka*iqyphi*iqyphi");
system.addEquation("sigxy = - ka *iqxphi * iqyphi");

system.addEquation("vx * (friction + eta*q^2) = (iqx + iqx^3*1/q^2 - iqx*iqy^2*1/q^2) * sigxx + (iqy + iqx^2* iqy*1/q^2 + iqx^2*iqy*1/q^2) * sigxy");
system.addEquation("vy * (friction + eta*q^2) = (iqx + iqx*iqy^2*1/q^2 + iqx*iqy^2*1/q^2) * sigxy + (-iqy - iqy^3*1/q^2 + iqx^2*iqy*1/q^2) * sigxx");
```

**Caveats of the parser**

Parameters should not have any reserved terms for wavelength forms, "q", "iqx", "iqy" and "1/q", and of course parameters and fields should not share names.

Parenthesis can be used to group prefactors, but not fields, and only one set of parenthesis can be used per term, so, as in the example above,
```+ ( a *q^2 + k*q^4)*phi```
is correct. But
```+ ( a * q^2 + b*q^2 * phi) * phi```
wouldn't work.

Likewise,
```+ k * (a*q^2 + k*q^4)*phi```
should be rewritten as
``` + (k*a*q^2 + k*k*q^4)*phi```

So everything in the parenthesis is interpreted as a sum of prefactors, and only the `+` or `-` sign is used from outside the parenthesis.

Parameters and numbers can be divided only if written as `1/parameter`. If a term has a prefactor of the form `a/b * field`, it must be written as `a*1/b*field`.