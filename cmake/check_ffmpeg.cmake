# Checks that an FFmpeg build provides what Gufo runs it for.
#
#   cmake -DFFMPEG=<ffmpeg> -DFFPROBE=<ffprobe> -DWORK_DIR=<dir> -P check_ffmpeg.cmake
#
# Gufo decodes the user's media with ffmpeg/ffprobe and libavcodec (any
# common container and codec), resamples with the fps, scale, pad and setsar
# filters, and encodes generated video as H.264 (libx264) + AAC in MP4. The
# Nix FFmpeg (.devops/nix/ffmpeg.nix) runs this as its install check, so a
# configuration that drops any of these fails the build; CTest repeats it
# against the configured executables.

cmake_minimum_required(VERSION 3.21)

foreach(var FFMPEG FFPROBE WORK_DIR)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "check_ffmpeg: ${var} is not set")
  endif()
endforeach()

# Decoders, by name: FFmpeg selects them for these codecs.
set(decoders
  h264 hevc vp8 vp9 libdav1d mpeg4 mpeg2video mpeg1video mjpeg prores
  theora vc1 wmv2 wmv3 h263 msmpeg4 flv dnxhd ffv1 rawvideo png gif webp
  jpeg2000 aac mp3 opus vorbis flac alac ac3 eac3 speex pcm_s16le pcm_f32le)
# Demuxers, by any of their comma-separated names.
set(demuxers
  mov mp4 matroska webm avi flv mpegts mpeg ogg wav mp3 aac flac gif image2
  rawvideo f32le asf dash hls libopenmpt)
set(muxers mp4 rawvideo)
set(encoders libx264 aac rawvideo)
set(filters fps scale pad setsar format)
set(protocols file pipe)

function(run_ffmpeg out_var)
  execute_process(COMMAND ${ARGN}
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT result EQUAL 0)
    string(REPLACE ";" " " command "${ARGN}")
    message(FATAL_ERROR "check_ffmpeg: '${command}' failed (${result}):\n${error}")
  endif()
  set(${out_var} "${output}" PARENT_SCOPE)
endfunction()

# Each listing row is "<flags> <names> <description>"; collect the names.
function(listed_names kind out_var)
  run_ffmpeg(output "${FFMPEG}" -hide_banner -${kind})
  string(REPLACE "\n" ";" lines "${output}")
  set(names "")
  set(table OFF)
  foreach(line IN LISTS lines)
    if(line MATCHES "^ *-+ *$" OR line MATCHES "^ *=+ *$")
      set(table ON)
    elseif(table AND line MATCHES "^ *[^ ]+ +([^ ]+)")
      string(REPLACE "," ";" row "${CMAKE_MATCH_1}")
      list(APPEND names ${row})
    elseif(kind STREQUAL "filters" AND line MATCHES "^ *[^ ]+ +([^ ]+) +[^ ]+->[^ ]+")
      # FFmpeg 6.1 omits the separator. Only filter rows have an I/O column
      # such as V->V, so the legend cannot contribute a name.
      list(APPEND names "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  set(${out_var} "${names}" PARENT_SCOPE)
endfunction()

set(missing "")
foreach(kind decoders demuxers muxers encoders filters)
  listed_names(${kind} available)
  foreach(name IN LISTS ${kind})
    if(NOT name IN_LIST available)
      list(APPEND missing "${kind}:${name}")
    endif()
  endforeach()
endforeach()
run_ffmpeg(output "${FFMPEG}" -hide_banner -protocols)
string(FIND "${output}" "Output:" outputs_start)
string(SUBSTRING "${output}" 0 ${outputs_start} input_protocols)
foreach(name IN LISTS protocols)
  if(NOT input_protocols MATCHES "\n *${name}\n")
    list(APPEND missing "protocols:${name}")
  endif()
endforeach()
if(missing)
  string(REPLACE ";" ", " missing "${missing}")
  message(FATAL_ERROR "check_ffmpeg: ${FFMPEG} lacks ${missing}")
endif()

# Encode as the gufo-media-service crate does, then decode it back as Gufo's video input.
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
set(clip "${WORK_DIR}/clip.mp4")
run_ffmpeg(output "${FFMPEG}" -nostdin -v error -y
  -f lavfi -i testsrc2=size=96x64:rate=10:duration=1
  -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1
  -map 0:v:0 -map 1:a:0 -c:a aac -b:a 192k
  -vf "scale=63:47,pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -preset fast -crf 18
  -pix_fmt yuv420p -movflags +faststart -f mp4 "${clip}")
run_ffmpeg(streams "${FFPROBE}" -v error -show_entries
  stream=codec_name,width,height -of csv=p=0 "${clip}")
string(STRIP "${streams}" streams)
string(REPLACE "\n" ";" streams "${streams}")
if(NOT streams STREQUAL "h264,64,48;aac")
  message(FATAL_ERROR "check_ffmpeg: the H.264 + AAC encode probes as '${streams}'")
endif()
set(raw "${WORK_DIR}/frames.rgba")
run_ffmpeg(output "${FFMPEG}" -nostdin -v error -y -i "${clip}" -map 0:v:0
  -vf "fps=5,scale=32:24:flags=lanczos,setsar=1" -frames:v 6
  -f rawvideo -pix_fmt rgba "${raw}")
file(SIZE "${raw}" raw_bytes)
if(NOT raw_bytes EQUAL 15360)
  message(FATAL_ERROR "check_ffmpeg: decoded ${raw_bytes} bytes, expected 5 RGBA frames")
endif()
file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "check_ffmpeg: ${FFMPEG} provides Gufo's codecs, formats and filters")
