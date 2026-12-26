-- Sephiroth (18-116L): Back Attack
-- When Sephiroth enters the field, choose 1 dull Forward opponent controls.
-- Break it.
-- When Sephiroth attacks, select 1 of the 2 following actions.
-- "Your opponent discards 1 card."
-- "Choose 1 Forward of cost 2 or less. Break it."
local CHEAP = { kind = "Forward", max_cost = 2 }
return {
    keywords = { "Back Attack" },
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", dull = true })
        if target then target:destroy() end
    end,
    on_attack = function(ctx)
        local mode = ctx:select_mode({
            "Your opponent discards 1 card.",
            "Break a Forward of cost 2 or less.",
        }, { true, ctx:has_target(CHEAP) })
        if mode == 1 then
            ctx:discard_from_hand("opponent", 1)
        elseif mode == 2 then
            local target = ctx:choose_target(CHEAP)
            if target then target:destroy() end
        end
    end,
}
