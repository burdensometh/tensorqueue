# TensorQueue

TensorQueue is a deterministic CPU device runtime for small tensor workloads. Device work overlaps across streams, engines and lane slots on a virtual clock. The runtime executes the numeric kernels, enforces byte hazards, and publishes writes at completion. Python 3.11 or newer and its standard library are sufficient.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m tensorqueue run examples/lifecycle.v1.json --check
python3 -B -m tensorqueue verify examples/lifecycle.v1.json examples/lifecycle.evidence-v1.json
python3 -B -m tensorqueue inspect examples/lifecycle.evidence-v1.json --label read-old
python3 -B -m tensorqueue replay examples/lifecycle.v1.json 0,6,9-12 --view response --view buffer
python3 -B -m tensorqueue workload scores --check
python3 -B -m tensorqueue workload fan-in --width 16 --reads 128
```

## Execution contract

- The controller creates an arena and configures device engines and lanes. Every stream maps to one lane. Copy, fill and transpose copy use the copy engine. Other kernels use compute. Barriers occupy a lane slot without using an engine slot.
- Allocation names can be reused after retirement. A new name binding creates a new generation. Commands pin the generation they admitted, including when they later start after retirement. Retirement removes that generation's names immediately. Bytes return to the arena when its final pin is released.
- Logical views can be dense, signed-stride, transposed or broadcast. Hazards use conservative half-open byte spans qualified by allocation generation. Writes require disjoint logical elements. Operations capture all input values at dispatch, so overlapping input and output views have defined behavior.
- Submissions, cancellation and host observations leave the clock unchanged. A step dispatches ready jobs and advances to the next device completion. At any tick, completions settle before new work starts. Larger stream priority dispatches first. Ticket order breaks ties. Commands reserve modeled scratch bytes in addition to their lane and engine slots.
- An admitted command waits for its live stream predecessor, explicit prerequisites, relevant hazards and any active device barrier. Any unsuccessful admitted prerequisite blocks the command. A later admission considers live implicit edges and any explicit edge it names.
- Cancelling a command retires its hazard footprint and storage lease, so a dependent whose only edge to it is a byte hazard is released instead of blocked: it starts on the last committed bytes once its remaining conditions allow. Edges that also carry stream, explicit or barrier reasons, and failed or blocked prerequisites, still block. The cancelled command's late completion is discarded without publishing, its freed reservations are visible in inspections, and the released dependent's reads and progress appear in the queue log.
- A failed or cancelled command leaves its target bytes untouched. Kernel exceptions and injected start, compute and commit failures return terminal errors. A script can inspect the last committed bytes while commands are in flight.
- Use the native evidence document to compare the queue timeline and allocation lifecycle with the independent sequential simulator. The optional visibility report uses enclosing byte spans. The allocator analysis bounds serialized event timing at each enclosing host action.

The named operators are copy, fill, add, multiply, AXPY, clamp, reduction, matrix multiplication, gather, scatter-add, compare-select, softmax, transpose copy and direct 1D convolution. Shapes and attribute validation occur at admission. Inputs and outputs reside entirely in memory. The device itself uses no host threads, GPU libraries or wall-clock sleeps.

```python
from tensorqueue import Command, DType, Engine, Opcode

device = Engine()
device.storage.define_tensor("output", (2,), DType.I32)
device.submit(Command("fill", Opcode.FILL, "main", output="output",
                      ticks=3, attrs={"value": 7}))
assert device.output("output") == (0, 0)
device.advance(3)
assert device.output("output") == (7, 7)
device.assert_idle()
```

The v1 JSON scenario declares capacity, lanes, engine slots, streams, actions and output names. `examples/lifecycle.v1.json` covers overlapping generations, stream edges and a device fence. `examples/fault.v1.json` covers commit failure, a blocked reader, independent progress and cancellation. Its expected failure is reflected in the process exit code when `--strict` is supplied.

The `storage.archive` API reads and writes checksummed bundles of committed logical tensor values. A bundle records dtype, shape, and dense little-endian bytes for each exported view. A replay point can describe an in-flight action prefix reconstructed from a scenario. It is an observation of the runtime at that prefix.
