-- Rosa (Backup): Whenever a Forward you control is chosen by your opponent's
-- Summon, you may draw 1 card.
-- Protect 《S》《Dull》: During this turn, if a Forward you control is dealt
-- damage less than its power, the damage becomes 0 instead.
return {
    on_ally_chosen_by_opponent = function(ctx)
        local chosen = ctx:chosen_target()
        if not ctx:chosen_by_summon() or chosen == nil or not chosen:is_forward() then return end
        if ctx:may() then ctx:draw(1) end
    end,
    activated = {
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            ctx:add_turn_effect("prevent_damage_below_power")
        end,
    },
}
