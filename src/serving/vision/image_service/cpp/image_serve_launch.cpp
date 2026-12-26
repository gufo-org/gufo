#include "src/serving/vision/image_service/cpp/image_serve_launch.hpp"

#include <utility>

#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/vision/image_service/cpp/image_model.hpp"

namespace gufo::server {

GufoImageHost ImageLaunch::host() {
  return {
      .context = this,
      .select_provider = [](void* context, GufoServeWriteFn write,
                            void* write_ctx) noexcept -> int {
        return ImageStatus(write, write_ctx, [&] {
          auto& self = *static_cast<ImageLaunch*>(context);
          self.provider_ = &SelectImageProvider(self.registry_, self.root_,
                                                self.host_.provider_options());
          const auto id = ServeBytes(self.provider_->id);
          write(write_ctx, id.data, id.len);
          return GUFO_IMAGE_OK;
        });
      },
      .open_model = [](void* context, GufoImageModel* calls,
                       GufoServeWriteFn write,
                       void* write_ctx) noexcept -> int {
        return ImageStatus(write, write_ctx, [&] {
          auto& self = *static_cast<ImageLaunch*>(context);
          auto model = std::make_shared<ImageModel>(CreateImageRunner(
              *self.provider_, self.root_, self.host_.provider_options()));
          *calls = model->calls();
          *self.model_ = std::move(model);
          return GUFO_IMAGE_OK;
        });
      },
      .log = LogImage,
  };
}

}  // namespace gufo::server
