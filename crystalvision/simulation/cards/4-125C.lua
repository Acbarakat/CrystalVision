-- Clione (4-125C): When either player casts a Summon, put Clione into the
-- Break Zone. If you do so, cancel the Summon's effect.
-- When Clione is put from the field into the Break Zone, draw 1 card.
return {
    on_summon_cast = function(ctx)
        local clione = ctx:source()
        if not clione or not clione:is_on_field() then return end
        local cast = ctx.event.card
        clione:put_in_break_zone()
        ctx:cancel_summon(function(item) return item.card == cast end)
    end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone" then ctx:draw(1) end
    end,
}
