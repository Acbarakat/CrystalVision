-- Hades (VII Summon): Choose 1 Forward and 1 Backup opponent controls. Dull the
-- Forward and return the Backup to its owner's hand. Your opponent discards 1
-- card from his/her hand.
return {
    on_play = function(ctx)
        local forward = ctx:choose_opponent_forward()
        if forward then forward:dull() end
        local backup = ctx:choose_backup_filtered("opponent")
        if backup then backup:return_to_hand() end
        ctx:discard_opponent_card()
    end,
}
