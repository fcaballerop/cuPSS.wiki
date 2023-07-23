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

* `evolver(bool cuda, int sx, int sy, float dx, float dy, float dt, int saveFreq)`: evolver constructor, its parameters are:
  * `cuda`: sets whether the evolver will run on GPU (`cuda=true`) or CPU (`false`)
  * `sx` and `sy`: size of the system in $x$ and $y$. For one-dimensional problems, `sy` must be set to `1`.
  * `dx` and `dy`: size of each lattice site
  * `dt`: size of the timestep
  * `saveFreq`: The evolver will save the state of its fields every `saveFreq` timesteps

* `int createField(std::string name, bool isDynamic)`: creates a new field and stores it in the evolver `fields` vector.
  * `name`: string the field is identified with. Two fields should not have the same name
  * `isDynamic`: `true` if the field is updated through time derivatives, `false` if its value is computed every timestep as a function of the rest of the fields.

* `int createTerm(std::string field, const std::vector<pres> &prefactors, const std::vector<std::string> &product)`: creates a new term associated to one of the existing fields
  * `field`: string with the name of the field this term is associated to
  * `prefactors`: vector of pres structures, the sum of which is the prefactor to this term in Fourier space
  * `product`: vector of strings associated to fields, the product of which makes the term. For linear terms, the vector contains only one component.