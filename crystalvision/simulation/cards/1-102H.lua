-- Kimahri (Earth, 1-102H): Ronso Rage 《S》《土》《土》: Choose 1 Forward
-- opponent controls. Kimahri gains its Special Ability until the end of the
-- turn. You can use this ability without paying any cost but only once.
return {
    activated = {
        cp_cost = { "Earth", "Earth" },
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
            if target then
                ctx:source():gain_special_abilities_of(target, true)
            end
        end,
    },
}
