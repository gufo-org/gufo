# Mixed LoRA decode batches

`TextLoraRegistration::mixed_decode` defaults to false. A provider can set it to accept ready requests at different scales of this LoRA, including stock, in one decode batch when it is the only registration. Each state retains its installed selection and exact cache identity. Existing providers keep equal-selection batching after rebuilding.
