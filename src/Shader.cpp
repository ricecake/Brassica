#include "Shader.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "constants.h"
#include "spdlog/spdlog.h"

namespace brassica {

	namespace {

		std::string normalizePath(const std::string& path) {
			namespace fs = std::filesystem;
			try {
				fs::path    p(path);
				std::string normalized = fs::weakly_canonical(p).string();
				std::replace(normalized.begin(), normalized.end(), '\\', '/');
				return normalized;
			} catch (...) {
				std::string normalized = path;
				std::replace(normalized.begin(), normalized.end(), '\\', '/');
				return normalized;
			}
		}

		std::string generateIncludeGuard(const std::string& path) {
			std::string guard = "G";
			for (char c : path) {
				if (std::isalnum(static_cast<unsigned char>(c))) {
					guard += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
				} else if (!guard.empty() && guard.back() != '_') {
					guard += '_';
				}
			}
			while (!guard.empty() && guard.back() == '_') {
				guard.pop_back();
			}
			return guard;
		}

		std::string loadFileRaw(const std::string& path) {
			std::ifstream file(path, std::ios::in | std::ios::binary);
			if (file.is_open()) {
				std::stringstream buffer;
				buffer << file.rdbuf();
				return buffer.str();
			}

			// Try fallback locations if relative path wasn't found directly
			std::vector<std::string> fallbacks = {
				"bin/" + path,
				std::string(BRASSICA_BUILD_DIR) + "/bin/" + path,
				std::string(BRASSICA_BUILD_DIR) + "/" + path,
				std::string(BRASSICA_BUILD_DIR) + "/../" + path
			};

			for (const auto& fb : fallbacks) {
				std::ifstream fbFile(fb, std::ios::in | std::ios::binary);
				if (fbFile.is_open()) {
					std::stringstream buffer;
					buffer << fbFile.rdbuf();
					return buffer.str();
				}
			}

			return "";
		}

		std::string resolveIncludePath(
			const std::filesystem::path& requestingPath,
			const std::string&           includePath,
			std::vector<std::string>&    attemptedPaths
		) {
			namespace fs = std::filesystem;

			std::vector<fs::path> baseCandidates;
			if (!requestingPath.empty() && requestingPath.has_parent_path()) {
				baseCandidates.push_back(requestingPath.parent_path() / includePath);
			}
			baseCandidates.push_back(fs::path("shaders") / includePath);
			baseCandidates.push_back(fs::path("external") / includePath);
			baseCandidates.push_back(fs::path("shaders") / "external" / includePath);
			baseCandidates.push_back(fs::path(includePath));

			std::vector<std::string> fallbacks = {
				"",
				"bin/",
				std::string(BRASSICA_BUILD_DIR) + "/bin/",
				std::string(BRASSICA_BUILD_DIR) + "/",
				std::string(BRASSICA_BUILD_DIR) + "/../"
			};

			std::string foundPath = "";

			for (const auto& base : baseCandidates) {
				std::string baseStr = base.string();
				std::replace(baseStr.begin(), baseStr.end(), '\\', '/');

				for (const auto& prefix : fallbacks) {
					std::string candidatePath = prefix + baseStr;

					if (std::find(attemptedPaths.begin(), attemptedPaths.end(), candidatePath) == attemptedPaths.end()) {
						attemptedPaths.push_back(candidatePath);
					}

					try {
						fs::path p(candidatePath);
						if (fs::exists(p) && !fs::is_directory(p)) {
							foundPath = candidatePath;
							break;
						}
					} catch (...) {
					}

					if (!loadFileRaw(candidatePath).empty()) {
						foundPath = candidatePath;
						break;
					}
				}

				if (!foundPath.empty()) {
					break;
				}
			}

			return foundPath;
		}

		class CustomIncluder: public shaderc::CompileOptions::IncluderInterface {
		public:
			explicit CustomIncluder(std::set<std::string>& includedFiles)
				: m_includedFiles(includedFiles) {}

			shaderc_include_result* GetInclude(
				const char*          requested_source,
				shaderc_include_type type,
				const char*          requesting_source,
				size_t               include_depth
			) override {
				namespace fs = std::filesystem;
				(void)type;
				(void)include_depth;

				fs::path                 requestingPath(requesting_source ? requesting_source : "");
				std::string              includePath(requested_source);
				std::vector<std::string> attemptedPaths;

				std::string fullPathStr = resolveIncludePath(requestingPath, includePath, attemptedPaths);

				if (fullPathStr.empty()) {
					std::string attemptedLog = "";
					for (const auto& pathTried : attemptedPaths) {
						attemptedLog += "  - " + pathTried + "\n";
					}
					spdlog::error(
						"Shader #include error: file '{}' not found (requested in '{}').\nSearch paths tried:\n{}",
						includePath,
						requestingPath.string(),
						attemptedLog
					);
					throw std::runtime_error(
						"Shader #include error: file '" + includePath + "' not found (requested in '" +
						requestingPath.string() + "')."
					);
				}

				auto* result = new shaderc_include_result();
				auto* container = new IncludeContainer();

				std::string normalized = normalizePath(fullPathStr);
				container->source_name = normalized;

				if (m_includedFiles.count(normalized)) {
					// Include guard safety boundary: return empty content to avoid duplicate definition
					container->content = "";
				} else {
					m_includedFiles.insert(normalized);
					std::string raw = loadFileRaw(normalized);

					// Perform macro replacements
					for (auto const& [placeholder, value] : Shader::GetReplacements()) {
						size_t pos = 0;
						while ((pos = raw.find(placeholder, pos)) != std::string::npos) {
							raw.replace(pos, placeholder.length(), value);
							pos += value.length();
						}
					}
					container->content = std::move(raw);
				}

				result->source_name = container->source_name.c_str();
				result->source_name_length = container->source_name.size();
				result->content = container->content.c_str();
				result->content_length = container->content.size();
				result->user_data = container;

				return result;
			}

			void ReleaseInclude(shaderc_include_result* data) override {
				if (data) {
					delete static_cast<IncludeContainer*>(data->user_data);
					delete data;
				}
			}

		private:
			struct IncludeContainer {
				std::string source_name;
				std::string content;
			};

			std::set<std::string>& m_includedFiles;
		};

		std::string loadShaderSourceInternal(
			const std::string&     path,
			std::set<std::string>& includedFiles,
			const std::string&     stageDefine = ""
		) {
			namespace fs = std::filesystem;
			fs::path    p(path);
			std::string normalizedPath = normalizePath(path);

			bool isTopLevel = includedFiles.empty();

			if (includedFiles.count(normalizedPath)) {
				// Prevent circular inclusion and ensure single inclusion
				return "";
			}

			std::string sourceCode = loadFileRaw(normalizedPath);
			if (sourceCode.empty() && !loadFileRaw(path).empty()) {
				sourceCode = loadFileRaw(path);
			}

			if (sourceCode.empty()) {
				if (!isTopLevel) {
					spdlog::error("Shader include file not found or empty: {}", path);
				}
				return "";
			}

			includedFiles.insert(normalizedPath);

			std::string        guard = generateIncludeGuard(normalizedPath);
			std::string        versionLine;
			std::istringstream iss(sourceCode);
			std::string        line;

			std::string preVersionContent;
			std::string postVersionContent;
			bool        foundVersion = false;
			uint32_t    currentLine = 0;

			while (std::getline(iss, line)) {
				++currentLine;
				std::string trimmed = line;
				size_t      firstNonWhitespace = trimmed.find_first_not_of(" \t\r\n");
				if (firstNonWhitespace != std::string::npos) {
					trimmed.erase(0, firstNonWhitespace);
				}

				if (trimmed.substr(0, 8) == "#include") {
					size_t firstQuote = line.find('"');
					size_t lastQuote = line.rfind('"');
					if (firstQuote != std::string::npos && lastQuote != std::string::npos && firstQuote < lastQuote) {
						std::string includePath = line.substr(firstQuote + 1, lastQuote - firstQuote - 1);

						std::vector<std::string> attemptedPaths;
						std::string fullPathStr = resolveIncludePath(p, includePath, attemptedPaths);

						if (!fullPathStr.empty()) {
							std::string includedSource = loadShaderSourceInternal(fullPathStr, includedFiles);
							std::string commentStart = "//START " + fullPathStr + "\n";
							std::string lineStart = "#line 1 \"" + fullPathStr + "\"\n";
							std::string commentEnd = "//END " + fullPathStr + " (returning to " + normalizedPath +
								")\n";
							std::string lineReturn = "#line " + std::to_string(currentLine + 1) + " \"" +
								normalizedPath + "\"\n";

							std::string block = commentStart + lineStart + includedSource;
							if (!includedSource.empty() && includedSource.back() != '\n') {
								block += "\n";
							}
							block += commentEnd + lineReturn;

							if (foundVersion) {
								postVersionContent += block;
							} else {
								preVersionContent += block;
							}
						} else {
							std::string attemptedLog = "";
							for (const auto& pathTried : attemptedPaths) {
								attemptedLog += "  - " + pathTried + "\n";
							}
							spdlog::error(
								"Shader #include error: file '{}' not found (requested in '{}').\nSearch paths tried:\n{}",
								includePath,
								normalizedPath,
								attemptedLog
							);
							throw std::runtime_error(
								"Shader #include error: file '" + includePath + "' not found (requested in '" +
								normalizedPath + "')."
							);
						}
						continue;
					}
				}

				if (!foundVersion) {
					if (trimmed.substr(0, 8) == "#version") {
						versionLine = line + "\n";
						foundVersion = true;
						continue;
					}
					preVersionContent += line + "\n";
				} else {
					postVersionContent += line + "\n";
				}
			}

			if (!foundVersion) {
				postVersionContent = preVersionContent;
				preVersionContent = "";
			}

			std::string shaderStageDefine = stageDefine;
			if (isTopLevel && shaderStageDefine.empty()) {
				std::string ext = p.extension().string();
				if (ext == ".vert")
					shaderStageDefine = "VERTEX_SHADER";
				else if (ext == ".frag")
					shaderStageDefine = "FRAGMENT_SHADER";
				else if (ext == ".geom")
					shaderStageDefine = "GEOMETRY_SHADER";
				else if (ext == ".comp")
					shaderStageDefine = "COMPUTE_SHADER";
				else if (ext == ".tcs" || ext == ".tesc")
					shaderStageDefine = "TESS_CONTROL_SHADER";
				else if (ext == ".tes" || ext == ".tese")
					shaderStageDefine = "TESS_EVALUATION_SHADER";
				else if (ext == ".mesh")
					shaderStageDefine = "MESH_SHADER";
				else if (ext == ".task")
					shaderStageDefine = "TASK_SHADER";
			}

			std::string finalSource = versionLine;
			if (isTopLevel && !shaderStageDefine.empty()) {
				finalSource += "#define " + shaderStageDefine + "\n";
			}
			if (isTopLevel) {
				finalSource += "#line 1 \"" + normalizedPath + "\"\n";
			}
			finalSource += "#ifndef " + guard + "\n";
			finalSource += "#define " + guard + "\n";
			finalSource += preVersionContent;
			finalSource += postVersionContent;
			finalSource += "#endif // " + guard + "\n";

			for (auto const& [placeholder, value] : Shader::GetReplacements()) {
				size_t pos = 0;
				while ((pos = finalSource.find(placeholder, pos)) != std::string::npos) {
					finalSource.replace(pos, placeholder.length(), value);
					pos += value.length();
				}
			}

			return finalSource;
		}

	} // namespace

	std::unordered_map<std::string, std::string>& Shader::GetReplacements() {
		static std::unordered_map<std::string, std::string> replacements;
		return replacements;
	}

	void Shader::RegisterConstant(const std::string& name, const std::string& value) {
		GetReplacements()["[[" + name + "]]"] = value;
	}

	void Shader::ClearConstants() {
		GetReplacements().clear();
	}

	void Shader::RegisterDefaultConstants() {
		auto& replacements = GetReplacements();
		if (replacements.find("[[BRASSICA_SAMPLER_NEAREST_CLAMP]]") == replacements.end()) {
			RegisterConstant("BRASSICA_SAMPLER_NEAREST_CLAMP", 0u);
		}
		if (replacements.find("[[BRASSICA_SAMPLER_LINEAR_CLAMP]]") == replacements.end()) {
			RegisterConstant("BRASSICA_SAMPLER_LINEAR_CLAMP", 1u);
		}
		if (replacements.find("[[BRASSICA_SAMPLER_LINEAR_REPEAT_MIP]]") == replacements.end()) {
			RegisterConstant("BRASSICA_SAMPLER_LINEAR_REPEAT_MIP", 2u);
		}
		if (replacements.find("[[BRASSICA_SAMPLER_NEAREST_REPEAT]]") == replacements.end()) {
			RegisterConstant("BRASSICA_SAMPLER_NEAREST_REPEAT", 3u);
		}
		if (replacements.find("[[BRASSICA_SAMPLER_LINEAR_REPEAT_U_CLAMP_V]]") == replacements.end()) {
			RegisterConstant("BRASSICA_SAMPLER_LINEAR_REPEAT_U_CLAMP_V", 4u);
		}
		if (replacements.find("[[BRASSICA_SAMPLER_NEAREST_REPEAT_U_CLAMP_V]]") == replacements.end()) {
			RegisterConstant("BRASSICA_SAMPLER_NEAREST_REPEAT_U_CLAMP_V", 5u);
		}
		// Default/pre-device-selection values for shading_rate.comp's local_size_x/y -- Engine.cpp's
		// InitVulkan() overrides these with the real device-clamped tile size well before this
		// function's own call site (InitGlobalDescriptors) ever runs, so the "if not already
		// present" guard here correctly leaves that real value alone in the full engine. Only
		// matters for callers that compile shading_rate.comp without ever running InitVulkan's
		// clamp logic -- test_shaders.cpp's standalone compile-everything validation, the
		// shaderResolver CLI tool with no explicit -C override -- where these give it a valid,
		// syntactically-correct value to compile against instead of leaving the [[...]] tags
		// unresolved.
		if (replacements.find("[[SHADING_RATE_TILE_WIDTH]]") == replacements.end()) {
			RegisterConstant("SHADING_RATE_TILE_WIDTH", constants::Class::ShadingRate::TileWidth);
		}
		if (replacements.find("[[SHADING_RATE_TILE_HEIGHT]]") == replacements.end()) {
			RegisterConstant("SHADING_RATE_TILE_HEIGHT", constants::Class::ShadingRate::TileHeight);
		}
		// Same rationale as SHADING_RATE above: helpers/constants.glsl interpolates these two
		// terrain-shape tags, and Engine.cpp's InitGlobalDescriptors registers the authoritative
		// values unconditionally -- the "if not already present" guard keeps that override winning
		// in the full engine while giving Engine-less callers (node tests, shaderResolver CLI)
		// valid defaults instead of leaving [[...]] tags to fail shader compilation.
		if (replacements.find("[[TERRAIN_TEXTURE_DIMENSION]]") == replacements.end()) {
			RegisterConstant("TERRAIN_TEXTURE_DIMENSION", constants::Class::Terrain::MapDim);
		}
		if (replacements.find("[[TERRAIN_LOD_LEVELS]]") == replacements.end()) {
			RegisterConstant("TERRAIN_LOD_LEVELS", constants::Class::Terrain::DefaultMaxLODs);
		}
		if (replacements.find("[[TERRAIN_MESHLETS_PER_ROW]]") == replacements.end()) {
			RegisterConstant("TERRAIN_MESHLETS_PER_ROW", constants::Class::Terrain::MeshletsPerRow);
		}
		if (replacements.find("[[TERRAIN_TOTAL_MESHLETS]]") == replacements.end()) {
			RegisterConstant("TERRAIN_TOTAL_MESHLETS", constants::Class::Terrain::TotalMeshlets);
		}
	}

	bool Shader::ResolveShader(const std::string& shaderPath, const std::string& outputPath) {
		RegisterDefaultConstants();

		Shader shader;
		if (!shader.LoadFromFile(shaderPath)) {
			spdlog::error("Failed to load shader for resolution: {}", shaderPath);
			return false;
		}

		const std::string& resolvedSource = shader.GetSource();

		size_t unresolvedPos = resolvedSource.find("[[");
		if (unresolvedPos != std::string::npos) {
			size_t endPos = resolvedSource.find("]]", unresolvedPos);
			std::string unresolvedTag = (endPos != std::string::npos)
				? resolvedSource.substr(unresolvedPos, endPos - unresolvedPos + 2)
				: "[[...";
			spdlog::warn("Shader '{}' contains unresolved variable interpolation tag: {}", shaderPath, unresolvedTag);
		}

		namespace fs = std::filesystem;
		fs::path inPath(shaderPath);
		std::string filename = inPath.filename().string();
		std::string resolvedFilename = "resolved_" + filename;

		fs::path outPath(outputPath);
		fs::path targetFilePath;
		if (fs::is_directory(outPath) || outputPath.empty() || outputPath.back() == '/' ||
			outputPath.back() == '\\' || outPath.extension().empty()) {
			targetFilePath = outPath / resolvedFilename;
		} else {
			targetFilePath = outPath.parent_path() / ("resolved_" + outPath.filename().string());
		}

		try {
			if (targetFilePath.has_parent_path()) {
				fs::create_directories(targetFilePath.parent_path());
			}
			std::ofstream outFile(targetFilePath, std::ios::out | std::ios::binary);
			if (!outFile.is_open()) {
				spdlog::error("Failed to open output file for writing: {}", targetFilePath.string());
				return false;
			}
			outFile << resolvedSource;
			outFile.close();
			spdlog::info("Successfully resolved shader '{}' -> '{}'", shaderPath, targetFilePath.string());
			return true;
		} catch (const std::exception& e) {
			spdlog::error("Exception writing resolved shader to {}: {}", targetFilePath.string(), e.what());
			return false;
		}
	}

	bool Shader::LoadFromFile(const std::string& filepath) {
		this->filePath = filepath;
		this->includedFiles.clear();

		std::string processedSource = loadShaderSourceInternal(filepath, this->includedFiles);
		if (processedSource.empty()) {
			spdlog::error("Failed to load or process shader file: {}", filepath);
			return false;
		}

		this->sourceCode = processedSource;
		return true;
	}

	bool Shader::CompileFromSource(
		vk::Device          device,
		const std::string&  source,
		shaderc_shader_kind kind,
		const char*         name
	) {
		sourceCode = source;
		shaderKind = kind;

		shaderc::Compiler       compiler;
		shaderc::CompileOptions options;
		options.SetOptimizationLevel(shaderc_optimization_level_performance);
		options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
		options.SetTargetSpirv(shaderc_spirv_version_1_5);
		options.AddMacroDefinition("BRASSICA_PERFORMANCE_OPTIMIZED", "1");
		options.SetIncluder(std::make_unique<CustomIncluder>(includedFiles));
		// OpLine/OpSource survive shaderc's own optimization passes (nothing here runs a separate
		// strip-debug-info pass) -- worth the small SPIR-V size increase so a Vulkan validation
		// error reports "file:line" instead of an opaque SPIR-V instruction index a developer has
		// to manually map back to source by hand.
		options.SetGenerateDebugInfo();

		auto result = compiler.CompileGlslToSpv(source, kind, name, options);
		if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
			spdlog::error("Shader compilation error ({}) :\n{}", name, result.GetErrorMessage());
			return false;
		}

		spirvCode.assign(result.cbegin(), result.cend());

		vk::ShaderModuleCreateInfo createInfo{};
		createInfo.setCodeSize(spirvCode.size() * sizeof(uint32_t));
		createInfo.setPCode(spirvCode.data());

		if (device) {
			try {
				shaderModule = device.createShaderModule(createInfo);
			} catch (const vk::SystemError& err) {
				spdlog::error("Failed to create Vulkan shader module for {}: {}", name, err.what());
				return false;
			}
		}

		++generation;
		return true;
	}

	bool Shader::CompileFromFile(vk::Device device, const std::string& filepath, shaderc_shader_kind kind) {
		if (!LoadFromFile(filepath)) {
			return false;
		}
		return CompileFromSource(device, sourceCode, kind, filepath.c_str());
	}

	bool Shader::Recompile(vk::Device device) {
		if (filePath.empty()) {
			spdlog::error("Cannot recompile shader without filepath");
			return false;
		}

		std::set<std::string> newIncludedFiles;
		std::string           newSource = loadShaderSourceInternal(filePath, newIncludedFiles);
		if (newSource.empty()) {
			spdlog::error("Failed to load shader file for recompile: {}", filePath);
			return false;
		}

		shaderc::Compiler       compiler;
		shaderc::CompileOptions options;
		options.SetOptimizationLevel(shaderc_optimization_level_performance);
		// Must match CompileFromSource's target exactly (vulkan_1_3/spirv_1_5) -- the engine's
		// actual device target is Vulkan 1.3 (Engine.cpp's VK_MAKE_API_VERSION(0, 1, 3, 0)), and a
		// hot-reloaded shader compiled against a newer target than the boot-time compile is a
		// latent, silent divergence: harmless only as long as no shader actually uses anything the
		// higher target would allow but the device doesn't guarantee.
		options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
		options.SetTargetSpirv(shaderc_spirv_version_1_5);
		options.AddMacroDefinition("BRASSICA_PERFORMANCE_OPTIMIZED", "1");
		options.SetIncluder(std::make_unique<CustomIncluder>(newIncludedFiles));
		options.SetGenerateDebugInfo();

		auto result = compiler.CompileGlslToSpv(newSource, shaderKind, filePath.c_str(), options);
		if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
			spdlog::error("Shader re-compilation error ({}) :\n{}", filePath, result.GetErrorMessage());
			return false;
		}

		std::vector<uint32_t> newSpirv(result.cbegin(), result.cend());

		vk::ShaderModuleCreateInfo createInfo{};
		createInfo.setCodeSize(newSpirv.size() * sizeof(uint32_t));
		createInfo.setPCode(newSpirv.data());

		vk::ShaderModule newModule{nullptr};
		if (device) {
			try {
				newModule = device.createShaderModule(createInfo);
			} catch (const vk::SystemError& err) {
				spdlog::error(
					"Failed to create Vulkan shader module during recompile for {}: {}",
					filePath,
					err.what()
				);
				return false;
			}
		}

		Destroy(device);
		sourceCode = std::move(newSource);
		includedFiles = std::move(newIncludedFiles);
		spirvCode = std::move(newSpirv);
		shaderModule = newModule;
		++generation;
		return true;
	}

	void Shader::Destroy(vk::Device device) {
		if (shaderModule) {
			device.destroyShaderModule(shaderModule);
			shaderModule = nullptr;
		}
	}

	vk::PipelineShaderStageCreateInfo Shader::GetStageCreateInfo(vk::ShaderStageFlagBits stage) const {
		vk::PipelineShaderStageCreateInfo createInfo{};
		createInfo.setStage(stage);
		createInfo.setModule(shaderModule);
		createInfo.setPName("main");
		return createInfo;
	}

	// ComputeShader
	bool ComputeShader::CompileComputeFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_compute_shader);
	}

	vk::PipelineShaderStageCreateInfo ComputeShader::GetStageCreateInfo() const {
		return Shader::GetStageCreateInfo(vk::ShaderStageFlagBits::eCompute);
	}

	// GraphicsShader
	vk::PipelineShaderStageCreateInfo GraphicsShader::GetStageCreateInfo() const {
		return Shader::GetStageCreateInfo(GetStageFlag());
	}

	// VertexShader
	bool VertexShader::CompileVertexFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_vertex_shader);
	}

	// FragmentShader
	bool FragmentShader::CompileFragmentFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_fragment_shader);
	}

	// GeometryShader
	bool GeometryShader::CompileGeometryFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_geometry_shader);
	}

	// TessControlShader
	bool TessControlShader::CompileTessControlFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_tess_control_shader);
	}

	// TessEvaluationShader
	bool TessEvaluationShader::CompileTessEvalFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_tess_evaluation_shader);
	}

	// MeshShader
	bool MeshShader::CompileMeshFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_mesh_shader);
	}

	// TaskShader
	bool TaskShader::CompileTaskFromFile(vk::Device device, const std::string& filepath) {
		return CompileFromFile(device, filepath, shaderc_glsl_task_shader);
	}

} // namespace brassica
