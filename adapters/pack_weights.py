"""Finish a local Optimum export one tensor at a time in its disposable build directory."""
from collections import Counter
from pathlib import Path
import sys

import onnx
from onnx import TensorProto
from onnx import external_data_helper as external


def pack(directory):
    # Optimum's standard consolidation holds all tensors and a second copy of the weights.
    # Use the same tensor order, offsets and 100-byte threshold as the pinned exporter.
    directory = directory.resolve()
    graph_path = directory / "model.onnx"
    graph = onnx.load(graph_path, load_external_data=False)
    tensors = list(external._get_all_tensors(graph))
    sources = {}
    for index, tensor in enumerate(tensors):
        if external.uses_external_data(tensor):
            info = external.ExternalDataInfo(tensor)
            source = (directory / info.location).resolve()
            if source.parent != directory or source.name == "model.onnx_data":
                raise ValueError("Expected individual tensor files in the temporary export.")
            sources[index] = source
    if not sources:
        raise ValueError("The exporter did not finish writing the individual tensor files.")
    uses = Counter(sources.values())
    output = directory / "model.onnx_data"
    with output.open("wb") as sink:
        for index, tensor in enumerate(tensors):
            offset = sink.tell()
            source = sources.get(index)
            if source is not None:
                info = external.ExternalDataInfo(tensor)
                start = info.offset or 0
                size = info.length or (source.stat().st_size - start)
                if size < 0 or start + size > source.stat().st_size:
                    raise ValueError("Incomplete tensor in temporary export.")
                with source.open("rb") as stream:
                    stream.seek(start)
                    if size + sys.getsizeof(b"") < 100:
                        tensor.raw_data = stream.read(size)
                        tensor.data_location = TensorProto.DEFAULT
                        del tensor.external_data[:]
                    else:
                        remaining = size
                        while remaining:
                            block = stream.read(min(remaining, 1024 * 1024))
                            if not block:
                                raise ValueError("Incomplete tensor in temporary export.")
                            sink.write(block)
                            remaining -= len(block)
                        tensor.raw_data = b""  # set_external_data requires this field.
                uses[source] -= 1
                if uses[source] == 0:
                    source.unlink()
            elif tensor.HasField("raw_data") and sys.getsizeof(tensor.raw_data) >= 100:
                sink.write(tensor.raw_data)
            if sink.tell() > offset:
                external.set_external_data(tensor, output.name, offset, sink.tell() - offset)
                tensor.ClearField("raw_data")
    onnx.save(graph, graph_path)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
