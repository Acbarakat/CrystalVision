-- Vincent: When Vincent attacks, Vincent gains First Strike until the end of
-- the turn. Special Ability 《S》《Dull》: Choose 1 Forward. Deal it 6000 damage.
return {
    on_attack = function(ctx)
        ctx:source():grant_keyword("First Strike")
    end,
    activated = {
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:deal_damage(6000) end
        end,
    },
}
