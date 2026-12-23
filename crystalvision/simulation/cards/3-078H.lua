-- Krile (3-078H): Spellblade: Fira 《S》《火》: Deal 6000 damage to all the
-- Forwards opponent controls.
-- Spellblade: Thundara 《S》《雷》: Choose up to 2 damaged Forwards. Break
-- them.
return {
    activated = {
        cp_cost = { "Fire" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
                forward:deal_damage(6000)
            end
        end,
    },
    activated2 = {
        cp_cost = { "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, target in ipairs(ctx:choose_targets({ kind = "Forward", damaged = true, count = 2, up_to = true })) do
                target:destroy()
            end
        end,
    },
}
