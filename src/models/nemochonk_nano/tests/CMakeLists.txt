gufo_add_test(nemochonk_nano_lora_test DISCOVER
  SOURCES nemochonk_lora_test.cpp
  LIBS gufo_nemochonk_nano
  LABELS cpu nemochonk-nano)

if(TARGET gufo_nemochonk_nano_hip)
  gufo_add_test(nemochonk_nano_lora_kernel_test DISCOVER
    SOURCES nemochonk_lora_kernel_test.hip
    LIBS gufo_nemochonk_nano_hip hip::host
    LABELS hip gpu rdna35 nemochonk-nano nemochonk-nano-gpu)
  gufo_add_test(nemochonk_nano_draft_shortlist_test
    SOURCES nemochonk_draft_shortlist_test.cpp
    LIBS gufo_nemochonk_nano_hip hip::host
    LABELS hip gpu rdna35 nemochonk-nano nemochonk-nano-gpu)
endif()
