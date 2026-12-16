# Extension scope snapshots with CMake 4.4

Additive. Comparing the CMake variables of extensions that vendor a shared
project no longer emits CMP0218 warnings for the deprecation settings.
Both snapshots still compare the variables, and the policy of the project
being configured is unchanged.

Migration: none required.
