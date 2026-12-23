-- Dorgann (3-063H): 《ダル》, remove Dorgann from the game: Choose 1 Forward.
-- Remove it from the game.
return {
    activated = {
        dull_source = true,
        remove_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:remove_from_game() end
        end,
    },
}
