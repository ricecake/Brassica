#pragma once

#include "types/AutoExposureData.hpp"
#include "ui/IWidget.hpp"

namespace brassica::ui {

	class LightingWidget: public IWidget {
	public:
		LightingWidget();

		void Draw() override;

		[[nodiscard]] std::string_view GetTitle() const override { return "Lighting"; }

		[[nodiscard]] std::string_view GetCategory() const override { return "Lighting"; }
	};

} // namespace brassica::ui
