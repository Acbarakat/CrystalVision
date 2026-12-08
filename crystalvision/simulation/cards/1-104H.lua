-- Kefka: 《Dull》: Choose 1 Forward you control. It gains +5000 power until
-- the end of the turn. At the end of the turn, break it.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "forward", scope = "mine" })
            if not target then return end
            target:gain_power(5000)
            ctx:at_end_of_turn(function(_end_ctx)
                target:destroy()
            end)
        end,
    },
}
