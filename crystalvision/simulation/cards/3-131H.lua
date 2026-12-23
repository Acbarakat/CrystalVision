-- Ghido (3-131H): Ghido does not activate during the Active Phase.
-- 《水》: Activate Ghido.
-- 《水》《1》《ダル》: Choose 1 Forward of cost 5 or more opponent controls. Put
-- it on top of its owner's deck.
return {
    no_active_phase_activate = true,
    activated = {
        cp_cost = { "Water" },
        on_resolve = function(ctx)
            ctx:source():activate()
        end,
    },
    activated2 = {
        cp_cost = { "Water", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "opponent", min_cost = 5 })
            if target then target:put_on_top_of_deck() end
        end,
    },
}
