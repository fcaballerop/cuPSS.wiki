This contains a list of members and methods of each class

## `evolver` class

This class contains a list of fields and is responsible for updating all fields and terms.

**Public members**

* `float dt`: Timestep size
* `float dtsqrt`: Square root of `dt`, used for stochastic equations. Initialized automatically
* `bool with_cuda`: whether or not this evolver will run on GPU
* `float currentTime`: stores the time at which the evolver is at a given time
* `int currentTimeStep`: stores the current timestep
* `std::vector<field*> fields`: vector of fields the evolver will compute

**Public methods**

* `evolver(bool cuda, int sx, float dx, float dt, int saveFreq)`: evolver constructor for a 1D system, its parameters are:
  * `cuda`: sets whether the evolver will run on GPU (`cuda=true`) or CPU (`false`)
  * `sx`: size of the system. For one-dimensional problems.
  * `dx`: size of each lattice site
  * `dt`: size of the timestep
  * `saveFreq`: The evolver will save the state of its fields every `saveFreq` timesteps

* `evolver(bool cuda, int sx, int sy, float dx, float dy, float dt, int saveFreq)`: evolver constructor for a 2D system, its parameters are:
  * `cuda`: sets whether the evolver will run on GPU (`cuda=true`) or CPU (`false`)
  * `sx` and `sy`: size of the system in $x$ and $y$. For one-dimensional problems, `sy` must be set to `1`.
  * `dx` and `dy`: size of each lattice site
  * `dt`: size of the timestep
  * `saveFreq`: The evolver will save the state of its fields every `saveFreq` timesteps

* `evolver(bool cuda, int sx, int sy, float dx, float dy, float dt, int saveFreq)`: evolver constructor for a 3D system, its parameters are:
  * `cuda`: sets whether the evolver will run on GPU (`cuda=true`) or CPU (`false`)
  * `sx`, `sy` and `sz`: size of the system in $x$, $y$, and $z$.
  * `dx`, `dy` and `dz`: size of each lattice site
  * `dt`: size of the timestep
  * `saveFreq`: The evolver will save the state of its fields every `saveFreq` timesteps

* `int createField(std::string name, bool isDynamic)`: creates a new field and stores it in the evolver `fields` vector.
  * `name`: string the field is identified with. Two fields should not have the same name
  * `isDynamic`: `true` if the field is updated through time derivatives, `false` if its value is computed every timestep as a function of the rest of the fields.

* `int addParameter(std::string name, float value)`: adds a parameter to the map of parameters, with name "name" and value "value", to be used when adding equations.
  * `name`: string with the name of the parameter
  * `value`: numerical value

* `int addEquation(std::string equation)`: passes equation to the parser, will throw errors and stop the program if there is any parsing error.

* `int addNoise(std::string field, std::string noise)`: adds stochastic noise to a field
  * `field`: name of the field to add stochasticity to
  * `noise`: string with the variance of the noise, for instance `noise="D"` will add a variance of parameter `D`, `noise=D*q^2` will add a wavelength-dependent variance.

* `float getParameter(std::string name)`: returns value of parameter `name` 

* `int existsField(std::string name)`: returns `1` if field `name` exists, `0` otherwise

* `int advanceTime()`: advances the evolver one timestep

* `void writeOut()`: writes all writeable fields to disk

* `void copyAllDataToHost()`: when running on GPU copies all field values to RAM

* `void setOutputField(std::string field, bool value)`: if `value` is true, field `field` will be written out to disk

* `int udpateParameter(std::string name, float value)`: it changes the value of the parameter `name` to `value`

* `int getSystemSizeX()`: returns number of lattice sites in X axis
* `int getSystemSizeY()`: returns number of lattice sites in Y axis
* `int getSystemSizeZ()`: returns number of lattice sites in Z axis

* `int getSystemPhysicalSizeX()`: returns physical system size in X axis
* `int getSystemPhysicalSizeY()`: returns physical system size in Y axis
* `int getSystemPhysicalSizeZ()`: returns physical system size in Z axis

* `void initializeUniform(std::string field, float value)`: sets the field `field` to `value` at every point in space

* `void initializeUniformNoise(std::string field, float value)`: sets the field `field` to a random value between `-value` and `value` at each point in space.

* `void initializeNormalNoise(std::string field, float mean, float var)`: sets the field `field` to a random value sampled from a uniform distribution with mean `mean` and variance `var`

* `void initializeHalfSystem(std::string field, float val1, float val2, float interface_width, int direction)`:

* `void initializeDroplet(std::string field, float val_in, float val_out, float radius, float interface_width, float center_x, float center_y, float center_z)`:

* `void addDroplet(std::string field, float value, float radius, float interface_width, float center_x, float center_y, float center_z)`:

## `field` class

This class holds pointers to the allocated memory of the field in RAM and video memory, Fourier transform plans, and a collection of the implicit and explicit terms that define the equation of the field. Objects of this class do not usually need to be interacted with by the user, which interacts with the system mostly through the evolver method.

**Public members**

* `bool hasCB`: if set to `true`, the function pointed by `callback` will be called on this field every timestep
* `void (*callback) (evolver *ev, float2 *field, int sx, int sy, int sz)`: pointer to a function that will be called every timestep if `hasCB` is true, passing a pointer to the evolver and to the field.
* `bool hasCBFourier`: if set to `true`, the function pointed by `callback` will be called on the Fourier transform of this field every timestep
* `void (*callbackFourier) (evolver *ev, float2 *field, int sx, int sy, int sz)`: pointer to a function that will be called every timestep if `hasCBFourier` is true, passing a pointer to the evolver and to the field in Fourier space.