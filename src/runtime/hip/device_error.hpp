#ifndef GUFO_RUNTIME_HIP_DEVICE_ERROR_HPP_
#define GUFO_RUNTIME_HIP_DEVICE_ERROR_HPP_

#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>

namespace gufo::hip {

// HIP errors that leave the device or its context unusable (sticky faults,
// device gone). A caller that has to tell a lost device apart from a rejected
// request reads DeviceError::lost instead of matching on the message: the
// runner reports a loss so the host marks the service lost, while every other
// HIP error stays an ordinary failure of one request.
inline bool IsDeviceLoss(hipError_t error) {
  switch (error) {
    case hipErrorNoDevice:
    case hipErrorDeinitialized:
    case hipErrorECCNotCorrectable:
    case hipErrorIllegalAddress:
    case hipErrorLaunchFailure:
    case hipErrorLaunchTimeOut:
    case hipErrorAssert:
    case hipErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

/// The error every checked HIP and hipBLAS call throws: the device is what
/// failed, not the request. `lost` records whether the device or its context
/// survives; a hipBLAS status carries no such signal, so the hipBLAS check
/// reports false and the caller treats the request as failed.
struct DeviceError : std::runtime_error {
  DeviceError(const std::string& message, bool lost_device)
      : std::runtime_error(message), lost(lost_device) {}

  bool lost;
};

}  // namespace gufo::hip

#endif  // GUFO_RUNTIME_HIP_DEVICE_ERROR_HPP_
