require "uri"

class VllmMetal < Formula
  desc "LLM inference server for Apple Silicon using vLLM"
  homepage "https://github.com/vllm-project/vllm-metal"
  # Pin a stable release; old development release assets are deleted.
  url "https://github.com/vllm-project/vllm-metal/releases/download/v0.36.0.post1/vllm_metal-0.36.0.post1-cp312-cp312-macosx_15_0_arm64.whl",
      using: :nounzip
  version "0.36.0.post1"
  sha256 "682b0c87df588f1691cd7d986b4911fbb649206fe0ef3f4057983391482841eb"
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on macos: :sequoia
  depends_on "python@3.12"

  # Wheels use relative library IDs. Expanding them to Cellar paths can exceed
  # their Mach-O header space and break MLX's native-extension linkage.
  preserve_rpath

  # Match .github/vllm-release-tag.commit at the plugin tag when updating.
  # The macOS CPU wheel supplies vLLM; this plugin provides Metal execution.
  resource "vllm" do
    url "https://github.com/vllm-project/vllm/releases/download/v0.36.0/vllm-0.36.0%2Bcpu-cp311-abi3-macosx_11_0_arm64.whl"
    version "0.36.0"
    sha256 "8e8d2816e1f3f1b700988d7f63b3483f8e7cfea4c4c710a3448449ed56016df9"
  end

  def install
    system "python3.12", "-m", "venv", libexec

    # Restore the wheel filename: Homebrew's cached download has a hash prefix
    # that pip cannot parse. Resolve both wheels together, including the
    # plugin's Git-pinned mlx-lm dependency and exact MLX version.
    wheel_name = File.basename(URI.parse(resource("vllm").url).path)
    vllm_wheel = buildpath/URI::DEFAULT_PARSER.unescape(wheel_name)
    cp resource("vllm").cached_download, vllm_wheel
    system libexec/"bin/pip", "install", vllm_wheel,
           buildpath/"vllm_metal-#{version}-cp312-cp312-macosx_15_0_arm64.whl"

    site_packages = libexec/"lib/python3.12/site-packages"
    torch_requirements = site_packages/"vllm_metal/requirements-torch.txt"
    system libexec/"bin/pip", "install", "-r", torch_requirements if torch_requirements.exist?

    # TVM-FFI uses wheel RECORD files to locate its own and xgrammar's native
    # libraries. Keep the files in pkgshare and link them back so cleanup preserves them.
    %w[apache_tvm_ffi xgrammar].each do |package|
      record = site_packages.glob("#{package}-*.dist-info/RECORD").fetch(0)
      (pkgshare/"#{package}.record").write record.read
      record.dirname.install_symlink pkgshare/"#{package}.record" => "RECORD"
    end

    bin.install_symlink libexec/"bin/vllm"
  end

  def caveats
    <<~EOS
      Start a server with:
        vllm serve <model>

      Python and the vLLM Metal plugin are installed in a private environment.
      No virtual environment activation is needed.
    EOS
  end

  test do
    assert_match resource("vllm").version.to_s, shell_output("#{bin}/vllm --version 2>&1")
    system libexec/"bin/python", "-c", <<~PYTHON
      import importlib.metadata
      import mlx.core as mx
      from vllm.platforms import current_platform
      from vllm_metal.metal import get_ops
      from vllm_metal.platform import MetalPlatform

      assert importlib.metadata.version("vllm-metal") == "#{version}"
      assert isinstance(current_platform, MetalPlatform), current_platform
      # Load the shipped extension and shaders, then execute a native kernel.
      key = mx.ones((1, 1, 64), dtype=mx.float16)
      value = key * 2
      key_cache = mx.zeros((1, 16, 1, 64), dtype=mx.float16)
      value_cache = mx.zeros((1, 16, 1, 64), dtype=mx.float16)
      slots = mx.array([3], dtype=mx.int64)
      keys, values = get_ops().reshape_and_cache(key, value, key_cache, value_cache, slots)
      assert mx.sum(keys).item() == 64
      assert mx.sum(values).item() == 128
    PYTHON
  end
end
