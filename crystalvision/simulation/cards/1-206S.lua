-- Biggs: when a Backup you control is put from the field into the Break
-- Zone, deal 1000 damage to all the Forwards opponent controls.
return {
    global_leave = true,
    on_leave_field = function(ctx)
        ctx:deal_damage_opponent_forwards(1000)
    end,
}
