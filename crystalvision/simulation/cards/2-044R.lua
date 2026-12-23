-- Mateus, the Corrupt: EX BURST Opponent puts 1 attacking Forward into the
-- Break Zone (he selects it; it is put there, not broken).
return {
    on_play = function(ctx)
        local forward = ctx:select_permanent({ kind = "Forward", attacking = true }, "opponent")
        if forward then forward:put_in_break_zone() end
    end,
}
