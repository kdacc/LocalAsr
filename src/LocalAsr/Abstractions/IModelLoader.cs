using LocalAsr.Inference;

namespace LocalAsr.Abstractions;

public interface IModelLoader
{
    void Validate(string modelDirectory);

    Task<OnnxInferenceSession> LoadAsync(string modelDirectory, CancellationToken cancellationToken = default);
}