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

The first parameter takes a string for a name it will be identified with, the second parameter is `true` if the system is dynamic, and `false` if it it's not dynamic (not being dynamic in this context means it will not be updated through a time derivative equation, but it will be assigned a value each timestep as a function of other fields). In this case `u` is a dynamic field so it must be `true`.

Now to each field we must add its **terms**, which represent the right hand side of the evolution equation. In this case there is only one term. Since it's a linear term on the field, we have to options; we can add it as an explicit term, which will be integrated forward in each Euler step, or as an implicit term, which will be integrated backward. Due to the higher stability of a backward integration, we will do it so. This can be done by pushing a `pres` structure into the `implicit` vector of the field.

```
system.fields[0]->implicit.push_back({-D, 1, 0, 0, 0});
```

This structure has five components, which define the prefactor that multiplies the field. The first component is numerical, the second is proportional to a laplacian $k^2$, the third and fourth are $x$ and $y$ derivatives $i k x$ and $i k y$ respectively, and the last term is an inverse wavenumber $1/|k|$. In this case the prefactor is $-D k^2$, and so our first component is `-D`. And the second component is the power the laplacian operator will be exponentiated by, in this case `1`.

The next step is to create an initial state. This can be done in the `real_array` member of the field. This is a `float2` array, used for Fourier transforms, that represents the _complex_ values of $u$ in real space. The second component of which must be then $0$ since it must be real. We create an initial state made of a Gaussian curve:

```
for (int j = 0; j < NY; j++)
{
    for (int i = 0; i < NX; i++)
    {
        int index = j * NX + i;
        system.fields[0]->real_array[index].x = ((float)NX) * std::exp(-(((float)i - (float)NX/2.0f)*((float)i - (float)NX/2.0f) + ((float)j - (float)NY/2.0f)*((float)j - (float)NY/2.0f))/(0.1f * (float)(NX*NX)));
        system.fields[0]->real_array[index].y = 0.0f;
    }
}
```

Since this will run on GPU, we must then copy this data to its array allocated in the graphic card's memory, and Fourier transform it:

```
cudaMemcpy(system.fields[0]->real_array_d, system.fields[0]->real_array, NX*NY*sizeof(float2), cudaMemcpyHostToDevice);
system.fields[0]->toComp();
```

We then initialize each field, which will precompute the the prefactors it will have to multiply the field with each timestep

```
for (int i = 0; i < system.fields.size(); i++)
{
    system.fields[i]->prepareDevice();
    system.fields[i]->precalculateImplicit(system.dt);
}
```

We then tell the evolver this one field must be written to disk

```
system.fields[0]->outputToFile = true;
```

And finally we can integrate the equation, in this case for $50000$ timesteps:

```
int steps = 50000;
system.printInformation();

for (int i = 0; i < steps; i++)
{
    system.advanceTime();
}
```

A directory called `data` should have been created before running the code, and the values of $u$ every 100 timesteps will have been written there. This can now be plotted through any other software:

![](https://github.com/fcaballerop/cuPSS/blob/main/img/diffusion_det.gif)

See [here](https://github.com/fcaballerop/cuPSS/blob/main/examples/diffusion.cpp) for full code.

### Adding nonlinearities (Cahn-Hilliard equation)

This example will run through the integration of the Cahn-Hilliard equation to illustrate how to include nonlinear terms. The equation, in real and Fourier space, is as follows

$$
\begin{aligned}
\partial_t \phi(r,t) & = \nabla^2\left(a\phi+b\phi^3 - K \nabla^2\phi\right)\\
\partial_t \phi(k,t) & = -(a k^2 + K k^4)\phi(k,t) - b k^2 \mathcal F[\phi(r,t)^2]
\end{aligned}
$$

As in the previous example, we have a single field. In this case, there two linear terms that we will add _implicitly_, proportional to $a$ and $K$:

```
system.createField("phi", true);

system.fields[0]->implicit.push_back({1.0f, 1, 0, 0, 0});
system.fields[0]->implicit.push_back({-1.0f, 2, 0, 0, 0});
```

These two numerical prefactors are equivalent to $a=-1$ and $K=1$, and thus describes phase separation.

The nonlinear term cannot be added implicitly, and must be added through the `createTerm` method:

```
system.createTerm("phi", {{-1.0f, 1, 0, 0, 0}}, {"phi", "phi", "phi"});
```

The first argument is the field we're adding the term to, in this case `phi`. The second argument is a vector of prefactors $p_i$, while the third is a vector of fields $\phi_i$. The way this is interpreted is that the time evolution of `phi` has a term of the form $\partial_t \phi = \ldots + (\sum_i p_i)\mathcal F[\prod_i \phi_i]$, where $\mathcal F$ is a Fourier transform. In this case, there is only one prefactor: $-1.0 k^2$, and the product of 3 fields, $\phi^3$. The evolver will then transform `phi` to real space, cube it, and transform the result back to Fourier space. This allows us to use the fact that Fourier transform are faster than generic convolutions.

The rest of the code is as in the previous example. If we initialize with a random small noise, and run it, we would obtain something like this:

![](https://github.com/fcaballerop/cuPSS/blob/main/img/modelb.gif)

See [here](https://github.com/fcaballerop/cuPSS/blob/main/examples/modelb.cpp) for the full code.

### Static fields (Cahn-Hilliard + flow)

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