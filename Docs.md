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

* `in addEquation()`