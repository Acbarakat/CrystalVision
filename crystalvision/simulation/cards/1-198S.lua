-- Valefor: damage opposing Forwards, then activate Backups if you control Yuna.
return {
    on_play = function(ctx)
        ctx:deal_damage_opponent_forwards(3000)
        if ctx:controls_card_name("Yuna") then
            ctx:activate_backups()
        end
    end,
}
