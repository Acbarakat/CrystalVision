-- Sazh (XIII): 《Dull》: Choose 1 Forward. Deal it 2000 damage (4000 instead if
-- you have cast Card Name Brynhildr this turn). Sazh will not activate during
-- your next Active Phase (frozen: it stays dull through that Active Phase).
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then
                if ctx:cast_this_turn("Brynhildr") then
                    target:deal_damage(4000)
                else
                    target:deal_damage(2000)
                end
            end
            local source = ctx:source()
            if source then source:freeze() end
        end,
    },
}
