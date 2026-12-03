using LocalAsr.Inference;

namespace LocalAsr.Abstractions;

internal interface IModelLoader
{
    void Validate(string modelDirectory);

    Task<OnnxInferenceSession> LoadAsync(string modelDirectory, CancellationToken cancellationToken = default);
}
