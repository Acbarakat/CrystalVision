-- Chemist (FFT, Backup): When Chemist enters the field, choose 1 Forward. It
-- cannot be broken this turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_forward()
        if target then target:prevent_break() end
    end,
}
