{
  description = "tokenizers-zig — Zig-native HF-compatible tokenizers (Zig 0.17)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};

        # Zig 0.17.1 — nixos-25.05 caps at 0.14.1, so we fetch the official
        # upstream tarball and wrap it as a derivation. Per-system sha256s
        # were captured from the official ziglang.org/download/index.json
        # artifacts on 2026-12-31. The official binaries are the same artifacts
        # shipped to all 0.17.1 users; verifying the hash is the integrity contract.
        zigSources = {
          "x86_64-linux" = {
            url = "https://ziglang.org/download/0.17.1/zig-x86_64-linux-0.17.1.tar.xz";
            sha256 = "0ymix6kx49ka6lfpjxx9d1kajgg9x7kjqs7w1v70zzdw7hz8d09m";
          };
          "aarch64-linux" = {
            url = "https://ziglang.org/download/0.17.1/zig-aarch64-linux-0.17.1.tar.xz";
            sha256 = "15bpzv9iwypf43vww2dcks40wakndg53arldj4vl867b8rb6sm51";
          };
          "x86_64-darwin" = {
            url = "https://ziglang.org/download/0.17.1/zig-x86_64-macos-0.17.1.tar.xz";
            sha256 = "1dyvgln1spzkpzfbikx2mqd2ny3a3pl27ba6xs90rgcz64h7pw4s";
          };
          "aarch64-darwin" = {
            url = "https://ziglang.org/download/0.17.1/zig-aarch64-macos-0.17.1.tar.xz";
            sha256 = "13fxb41ivkpf414q72mw8rnwakkwfrgqkhd0r5zg2llq3rxbrwbm";
          };
        };

        zigSrc = zigSources.${system} or null;

        zig_0_17_1 =
          if zigSrc == null then
            throw "tokenizers-zig flake: no pinned Zig 0.17.1 tarball for system '${system}'. Add the sha256 to zigSources in flake.nix."
          else
            pkgs.stdenvNoCC.mkDerivation {
              pname = "zig";
              version = "0.17.1";
              src = pkgs.fetchurl {
                inherit (zigSrc) url sha256;
              };
              dontConfigure = true;
              dontBuild = true;
              dontFixup = true;
              installPhase = ''
                runHook preInstall
                mkdir -p $out/{bin,doc,lib}
                cp -r ./lib/* $out/lib/
                cp -r ./docs/* $out/doc/ 2>/dev/null || true
                install -Dm755 ./zig $out/bin/zig
                runHook postInstall
              '';
              meta = with pkgs.lib; {
                description = "General-purpose programming language and toolchain (0.17.1, pinned)";
                homepage = "https://ziglang.org/";
                license = licenses.mit;
                platforms = builtins.attrNames zigSources;
              };
            };

        pythonEnv = pkgs.python3.withPackages (ps: with ps; [ websockets ]);

        commonDeps = [
          zig_0_17_1
          pkgs.jq
          pkgs.curl
          pkgs.gawk
          pythonEnv
          pkgs.git
          pkgs.bashInteractive
          pkgs.coreutils
          pkgs.gnused
        ];
      in {
        devShells.default = pkgs.mkShell {
          buildInputs = commonDeps;
          shellHook = ''
            echo "tokenizers-zig devShell — Zig $(zig version), jq $(jq --version), python $(python3 --version 2>&1)"
            echo "Run: zig build test"
          '';
        };

        packages.zig = zig_0_17_1;

        # nix run .#test  → zig build test
        apps.test = {
          type = "app";
          program = toString (pkgs.writeShellScript "tokenizers-zig-test" ''
            set -euo pipefail
            export PATH=${pkgs.lib.makeBinPath commonDeps}:$PATH
            cd "$(${pkgs.git}/bin/git rev-parse --show-toplevel)"
            ${zig_0_17_1}/bin/zig build test --summary all
          '');
        };
      });
}
