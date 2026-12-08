-- Snow (XIII): When Snow attacks, choose 1 Forward opponent controls. Dull it.
-- If you have cast Card Name Shiva this turn, Freeze it also.
return {
    on_attack = function(ctx)
        local target = ctx:choose_opponent_forward()
        if target then
            target:dull()
            if ctx:cast_this_turn("Shiva") then target:freeze() end
        end
    end,
}
