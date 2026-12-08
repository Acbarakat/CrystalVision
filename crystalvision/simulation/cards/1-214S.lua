-- Yuna (X): once per turn when you cast a Summon, may dull to draw.
return {
    on_summon_cast = function(ctx)
        if ctx:event_player() ~= ctx.controller then return end
        if not ctx:mark_once_per_turn("summon") then return end
        local source = ctx:source()
        if source and source:is_active() and ctx:may() then
            source:dull()
            ctx:draw(1)
        end
    end,
}
