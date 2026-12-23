-- Syldra (3-135H, Summon): Choose up to 2 Forwards opponent controls. Return
-- them to their owners' hand.
return {
    on_play = function(ctx)
        for _, target in ipairs(ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2, up_to = true })) do
            target:return_to_hand()
        end
    end,
}
