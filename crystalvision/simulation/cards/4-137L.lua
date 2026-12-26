-- Mira (4-137L): The cost required to play your Monsters onto the field is
-- reduced by 1 (it cannot become 0).
-- When a Monster you control is put from the field into the Break Zone, you
-- may dull Mira if it is active. If you do so, search for a Monster with the
-- same name and add it to your hand.
return {
    play_cost_reduction = { { kind = "Monster", amount = 1, floor = 1 } },
    global_leave = true,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" or ctx:event_player() ~= ctx.controller then return end
        local left = ctx.event.card
        if left.card_type ~= "Monster" then return end
        local mira = ctx:source()
        if not mira or not mira:is_on_field() or mira:is_dull() then return end
        if not ctx:may() then return end
        mira:dull()
        local card = ctx:search({ kind = "Monster", name = left.name })
        if card then ctx:add_to_hand(card) end
    end,
}
