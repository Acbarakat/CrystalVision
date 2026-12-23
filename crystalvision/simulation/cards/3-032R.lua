-- Shiva (3-032R, Summon): Choose up to 2 Forwards opponent controls. Dull
-- them.
return {
    on_play = function(ctx)
        for _, target in ipairs(ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2, up_to = true })) do
            target:dull()
        end
    end,
}
