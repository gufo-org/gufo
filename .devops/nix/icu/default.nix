# Gufo's own ICU: the nixpkgs ICU libraries with a data library that holds only
# the items Gufo uses (keep.txt), about 4 MB of the 33 MB one. Nothing is
# compiled from ICU's sources: icupkg removes the other items from the
# release's prebuilt data package (data/in/icudt<major>l.dat), genccode turns
# the result into the data library, and libicuuc and libicui18n are copies of
# nixpkgs' that load it. Only Gufo links this ICU; the rest of the package set
# keeps nixpkgs'. A kept item missing from the package fails the build. The dev
# output has the pkg-config modules icu-uc and icu-i18n, which extensions name
# in their manifests.
{
  lib,
  stdenv,
  icu,
  patchelf,
  pkg-config,
}:

let
  major = lib.versions.major icu.version;
in
stdenv.mkDerivation {
  pname = "gufo-icu";
  inherit (icu) version src;

  outputs = [
    "out"
    "dev"
  ];

  nativeBuildInputs = [
    icu.dev
    patchelf
  ];

  dontConfigure = true;

  buildPhase = ''
    runHook preBuild
    data=source/data/in/icudt${major}l.dat
    grep -v '^#' ${./keep.txt} | sed '/^$/d' | sort -u > keep.lst
    icupkg --list "$data" | sort -u > all.lst
    missing=$(comm -23 keep.lst all.lst)
    if [ -n "$missing" ]; then
      echo "ICU data items in keep.txt missing from $data:" >&2
      echo "$missing" >&2
      exit 1
    fi
    comm -13 keep.lst all.lst > remove.lst
    icupkg --remove remove.lst "$data"
    icupkg --list "$data" | sort -u | cmp - keep.lst
    genccode --entrypoint icudt${major} --assembly gcc --filename icudata "$data"
    $CC -c icudata.S -o icudata.o
    $CC -shared -nostdlib -Wl,-soname,libicudata.so.${major} \
      -o libicudata.so.${icu.version} icudata.o
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib $dev
    install -m755 libicudata.so.${icu.version} $out/lib/
    for name in uc i18n; do
      install -m755 ${icu}/lib/libicu$name.so.${icu.version} $out/lib/
      rpath=$(patchelf --print-rpath $out/lib/libicu$name.so.${icu.version} | sed "s|${icu}/lib|$out/lib|g")
      patchelf --set-rpath "$rpath" $out/lib/libicu$name.so.${icu.version}
    done
    for name in data uc i18n; do
      ln -s libicu$name.so.${icu.version} $out/lib/libicu$name.so.${major}
      ln -s libicu$name.so.${icu.version} $out/lib/libicu$name.so
    done
    cp -r ${icu.dev}/include $dev/include
    mkdir -p $dev/lib/pkgconfig
    for name in uc i18n; do
      sed -e "s|^prefix *=.*|prefix = $out|" \
        -e "s|^libdir *=.*|libdir = $out/lib|" \
        -e "s|^includedir *=.*|includedir = $dev/include|" \
        -e '/^#/d' \
        ${icu.dev}/lib/pkgconfig/icu-$name.pc > $dev/lib/pkgconfig/icu-$name.pc
    done
    runHook postInstall
  '';

  # A program that finds ICU through pkg-config must link this ICU and run.
  doInstallCheck = true;
  nativeInstallCheckInputs = [ pkg-config ];
  installCheckPhase = ''
    runHook preInstallCheck
    export PKG_CONFIG_PATH=$dev/lib/pkgconfig
    cat > check.cpp <<'EOF'
    #include <unicode/normalizer2.h>
    #include <unicode/uniset.h>
    int main() {
      UErrorCode status = U_ZERO_ERROR;
      const icu::Normalizer2* nfc = icu::Normalizer2::getNFCInstance(status);
      const icu::UnicodeSet letters(u"[:L:]", status);
      return U_SUCCESS(status) && nfc != nullptr && letters.contains(u'a') ? 0 : 1;
    }
    EOF
    $CXX check.cpp $($PKG_CONFIG --cflags --libs icu-uc icu-i18n) -Wl,-rpath,$out/lib -o check
    ./check
    runHook postInstallCheck
  '';

  # The copies must not load nixpkgs' full data library.
  disallowedReferences = [ icu ];

  meta = icu.meta // {
    description = "ICU ${icu.version} with only the data Gufo uses";
  };
}
