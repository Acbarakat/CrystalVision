-- Golem: EX Burst Summon effect.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then
            if ctx:is_blocking(target) then
                target:gain_power(4000)
            else
                target:gain_power(2000)
            end
        end
    end,
}
